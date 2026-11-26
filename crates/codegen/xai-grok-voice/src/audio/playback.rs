//! PCM playback with pipe backpressure. EOF drains the device. Dropping a
//! cancelled sample kills the player, including sound buffered in the helper.
use anyhow::{Context, Result, ensure};
use std::process::Stdio;
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, ChildStdin, Command};

pub(crate) struct Speaker {
    child: Child,
    stdin: ChildStdin,
}

impl Speaker {
    pub fn open(rate: u32) -> Result<Self> {
        let mut last_error = None;
        for mut cmd in commands(rate)? {
            cmd.stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .kill_on_drop(true);
            xai_tty_utils::detach_command(&mut cmd);
            #[allow(clippy::disallowed_methods)] // Owned and reaped by the realtime sample.
            match cmd.spawn() {
                Ok(mut child) => {
                    let stdin = child.stdin.take().context("voice player has no stdin")?;
                    return Ok(Self { child, stdin });
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => last_error = Some(e),
                Err(e) => return Err(e.into()),
            }
        }
        Err(anyhow::anyhow!(
            "no audio player available (install pw-play, paplay, or aplay): {last_error:?}"
        ))
    }

    pub async fn write(&mut self, pcm: &[u8]) -> Result<()> {
        self.stdin
            .write_all(pcm)
            .await
            .context("speaker stopped accepting audio")
    }

    pub async fn finish(mut self) -> Result<()> {
        drop(self.stdin);
        let status = self.child.wait().await?;
        ensure!(status.success(), "voice player exited with {status}");
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn commands(rate: u32) -> Result<Vec<Command>> {
    let rate = rate.to_string();
    let mut pw = Command::new("pw-play");
    pw.args([
        "--raw",
        "--rate",
        &rate,
        "--channels",
        "1",
        "--format",
        "s16",
        "-",
    ]);
    let mut pa = Command::new("paplay");
    pa.args(["--raw", "--channels=1", "--format=s16le"])
        .arg(format!("--rate={rate}"));
    let mut alsa = Command::new("aplay");
    alsa.args(["-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", &rate]);
    Ok(vec![pw, pa, alsa])
}

#[cfg(not(target_os = "linux"))]
fn commands(rate: u32) -> Result<Vec<Command>> {
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.arg(crate::SPEAKER_PLAY_SUBCOMMAND)
        .arg(rate.to_string());
    Ok(vec![cmd])
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn run_playback_child_cli(args: Vec<String>) -> i32 {
    let result = (|| {
        let [rate] = args.as_slice() else {
            anyhow::bail!("expected PCM rate")
        };
        let rate: u32 = rate.parse()?;
        ensure!((8_000..=96_000).contains(&rate), "invalid PCM rate");
        render(rate)
    })();
    i32::from(result.is_err())
}

#[cfg(not(target_os = "linux"))]
fn render(rate: u32) -> Result<()> {
    use cpal::traits::{DeviceTrait, HostTrait};
    let device = cpal::default_host()
        .default_output_device()
        .context("no speaker")?;
    let config = device.default_output_config()?;
    macro_rules! play {
        ($($kind:ident => $sample:ty),+) => { match config.sample_format() {
            $(cpal::SampleFormat::$kind => render_pcm::<$sample>(&device, &config.into(), rate),)+
            other => anyhow::bail!("unsupported speaker format {other:?}"),
        } };
    }
    play!(F32 => f32, F64 => f64, I8 => i8, I16 => i16, I32 => i32, I64 => i64,
          U8 => u8, U16 => u16, U32 => u32, U64 => u64)
}

#[cfg(not(target_os = "linux"))]
fn render_pcm<T: cpal::SizedSample + cpal::FromSample<i16>>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    source_rate: u32,
) -> Result<()> {
    use cpal::traits::{DeviceTrait, StreamTrait};
    use std::io::{BufReader, Read};
    use std::sync::mpsc::{self, TryRecvError};

    let (tx, rx) = mpsc::sync_channel::<Vec<i16>>(8);
    let (done, drained) = mpsc::sync_channel(1);
    let mut samples = Vec::new().into_iter();
    let channels = usize::from(config.channels);
    let stream = device.build_output_stream(
        config,
        move |buf: &mut [T], _| {
            let mut exhausted_at_start = true;
            for frame in buf.chunks_mut(channels) {
                if samples.len() == 0 {
                    match rx.try_recv() {
                        Ok(chunk) => samples = chunk.into_iter(),
                        Err(TryRecvError::Disconnected) if exhausted_at_start => {
                            let _ = done.try_send(());
                        }
                        Err(_) => {}
                    }
                }
                let value = samples.next();
                exhausted_at_start &= value.is_none();
                frame.fill(T::from_sample(value.unwrap_or(0)));
            }
        },
        move |_| {
            // The producer may be blocked writing a full queue after device loss.
            // This is the dedicated speaker helper; exiting also breaks the parent pipe.
            std::process::exit(1);
        },
        None,
    )?;
    stream.play()?;
    let mut input = BufReader::new(std::io::stdin().lock());
    let out_rate = u64::from(config.sample_rate.0);
    let mut phase = 0u64;
    let mut prev = None;
    let mut chunk = Vec::with_capacity(512);
    let mut bytes = [0; 2];
    while let Ok(()) = input.read_exact(&mut bytes) {
        let next = i16::from_le_bytes(bytes);
        let start = prev.replace(next).unwrap_or(next);
        while phase < out_rate {
            let v = i64::from(start)
                + (i64::from(next) - i64::from(start)) * phase as i64 / out_rate as i64;
            chunk.push(v as i16);
            if chunk.len() == 512 {
                tx.send(std::mem::replace(&mut chunk, Vec::with_capacity(512)))?;
            }
            phase += u64::from(source_rate);
        }
        phase -= out_rate;
    }
    if !chunk.is_empty() {
        tx.send(chunk)?;
    }
    drop(tx);
    drained
        .recv_timeout(std::time::Duration::from_secs(5))
        .context("speaker did not drain")?;
    Ok(())
}
