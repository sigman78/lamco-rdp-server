//! Pointer shapes from the compositor's cursor capture session.
//!
//! portal-generic captures with `ext-image-copy-capture`, whose screen session can
//! only paint the pointer into the frames or leave it out. The same protocol offers
//! a *pointer cursor session* (`create_pointer_cursor_session`): position, hotspot
//! and the cursor image on its own. This module runs one on a separate Wayland
//! connection per captured output and turns it into cursor-only `RawFrameData`,
//! which lamco-pipewire's direct adapter forwards as `cursor_only_update` frames,
//! so the existing metadata cursor path sends shapes and the client draws the
//! pointer locally.
//!
//! Measured on COSMIC (cosmic-comp, Pop!_OS 24.04): `ready` for a cursor frame
//! comes back at once even when nothing changed, so the image is polled at a fixed
//! rate and only changes are passed on. The image is ARGB8888 with premultiplied
//! alpha; the RDP wire wants straight alpha, so it is un-premultiplied here.

#![allow(
    unsafe_code,
    reason = "memfd/mmap shm buffer for the cursor image, and poll on the Wayland fd"
)]

use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::SyncSender;
use std::time::{Duration, Instant};

use lamco_pipewire::ffi::VideoFormat;
use lamco_pipewire::frame::RawFrameData;
use lamco_pipewire::meta::{CursorBitmap, CursorMeta};
use tracing::{debug, info, warn};
use wayland_client::{
    Connection, Dispatch, QueueHandle, WEnum, delegate_noop,
    globals::{GlobalListContents, registry_queue_init},
    protocol::{wl_buffer, wl_output, wl_pointer, wl_registry, wl_seat, wl_shm, wl_shm_pool},
};
use wayland_protocols::ext::image_capture_source::v1::client::{
    ext_image_capture_source_v1, ext_output_image_capture_source_manager_v1,
};
use wayland_protocols::ext::image_copy_capture::v1::client::{
    ext_image_copy_capture_cursor_session_v1 as cursor_session,
    ext_image_copy_capture_frame_v1 as frame_v1, ext_image_copy_capture_manager_v1,
    ext_image_copy_capture_session_v1 as session_v1,
};

/// How often the cursor image is re-read (the compositor answers at once).
const POLL_INTERVAL: Duration = Duration::from_millis(16);
/// Resend the current state this often while nothing changes, so an update the
/// downstream channel dropped is repaired.
const HEARTBEAT: Duration = Duration::from_secs(1);

/// Stops the cursor thread when dropped or when `stop` is called.
pub struct CosmicCursorHandle {
    stop: Arc<AtomicBool>,
}

impl CosmicCursorHandle {
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
    }
}

impl Drop for CosmicCursorHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Start a cursor session for the output with wl_output global name `output_name`
/// (`None` = the first output), tagging updates with `monitor_index` (the stream's
/// node id, as the direct channel's frames carry it).
pub fn spawn(
    tx: SyncSender<RawFrameData>,
    output_name: Option<u32>,
    monitor_index: u32,
) -> Option<CosmicCursorHandle> {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_thread = Arc::clone(&stop);
    let spawned = std::thread::Builder::new()
        .name("cosmic-cursor".into())
        .spawn(move || {
            if let Err(e) = run(&tx, output_name, monitor_index, &stop_thread) {
                warn!("cosmic-cursor: cursor session ended: {e}");
            }
        });
    match spawned {
        Ok(_) => Some(CosmicCursorHandle { stop }),
        Err(e) => {
            warn!("cosmic-cursor: failed to spawn thread: {e}");
            None
        }
    }
}

struct Shm {
    buffer: wl_buffer::WlBuffer,
    ptr: *mut u8,
    len: usize,
    width: u32,
    height: u32,
    _fd: OwnedFd,
}

impl Drop for Shm {
    fn drop(&mut self) {
        self.buffer.destroy();
        // SAFETY: ptr/len come from the successful mmap in `alloc` and are unmapped once.
        unsafe {
            libc::munmap(self.ptr.cast(), self.len);
        }
    }
}

struct State {
    shm: wl_shm::WlShm,
    session: Option<session_v1::ExtImageCopyCaptureSessionV1>,
    size: (u32, u32),
    format: Option<wl_shm::Format>,
    buf: Option<Shm>,
    want_capture: bool,
    next_due: Instant,
    // What the client should know.
    on_output: bool,
    position: (i32, i32),
    hotspot: (i32, i32),
    shape: Option<CursorBitmap>,
    shape_id: u32,
    dirty: bool,
    stopped: bool,
}

impl State {
    fn alloc(&mut self, qh: &QueueHandle<Self>) -> Result<(), String> {
        self.buf = None;
        let (width, height) = self.size;
        if width == 0 || height == 0 {
            return Ok(());
        }
        let format = self.format.unwrap_or(wl_shm::Format::Argb8888);
        let len = (width * height * 4) as usize;
        // SAFETY: plain libc calls; the fd is owned right after creation.
        let fd = unsafe { libc::memfd_create(c"lamco-cursor".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return Err("memfd_create failed".into());
        }
        // SAFETY: fd is a fresh, valid descriptor we own.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        // SAFETY: fd is valid; len fits i64.
        if unsafe { libc::ftruncate(fd.as_raw_fd(), len as libc::off_t) } != 0 {
            return Err("ftruncate failed".into());
        }
        // SAFETY: mapping a memfd of exactly `len` bytes, shared, read/write.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err("mmap failed".into());
        }
        let pool = self.shm.create_pool(fd.as_fd(), len as i32, qh, ());
        let buffer = pool.create_buffer(
            0,
            width as i32,
            height as i32,
            (width * 4) as i32,
            format,
            qh,
            (),
        );
        pool.destroy();
        self.buf = Some(Shm {
            buffer,
            ptr: ptr.cast(),
            len,
            width,
            height,
            _fd: fd,
        });
        Ok(())
    }

    fn capture(&mut self, qh: &QueueHandle<Self>) {
        let (Some(session), Some(buf)) = (&self.session, &self.buf) else {
            return;
        };
        let frame = session.create_frame(qh, ());
        frame.attach_buffer(&buf.buffer);
        frame.damage_buffer(0, 0, buf.width as i32, buf.height as i32);
        frame.capture();
    }

    fn schedule(&mut self) {
        self.want_capture = true;
        self.next_due = Instant::now() + POLL_INTERVAL;
    }

    /// Read the captured image; record it if it differs from the current shape.
    fn take_image(&mut self) {
        let Some(buf) = &self.buf else { return };
        // SAFETY: the compositor finished writing (ready); ptr/len describe our mapping.
        let px = unsafe { std::slice::from_raw_parts(buf.ptr, buf.len) };
        let bitmap = if let Some(straight) = straight_alpha(px) {
            CursorBitmap {
                // wl_shm ARGB8888 is B,G,R,A in memory.
                format: VideoFormat::BGRA.as_raw(),
                width: buf.width,
                height: buf.height,
                stride: (buf.width * 4) as i32,
                pixels: straight,
            }
        } else {
            // SPA's invisible pointer: a bitmap with no pixels.
            CursorBitmap {
                format: VideoFormat::BGRA.as_raw(),
                width: 0,
                height: 0,
                stride: 0,
                pixels: Vec::new(),
            }
        };
        let changed = self.shape.as_ref().is_none_or(|old| {
            old.width != bitmap.width || old.height != bitmap.height || old.pixels != bitmap.pixels
        });
        if changed {
            self.shape_id = self.shape_id.wrapping_add(1).max(1);
            debug!(
                "cosmic-cursor: new shape {}x{} hotspot {:?} (id {})",
                bitmap.width, bitmap.height, self.hotspot, self.shape_id
            );
            self.shape = Some(bitmap);
            self.dirty = true;
        }
    }

    fn update(&self, monitor_index: u32) -> RawFrameData {
        let cursor = if self.on_output {
            CursorMeta {
                id: self.shape_id.max(1),
                position: self.position,
                hotspot: self.hotspot,
                bitmap_offset: 0,
                bitmap: self.shape.clone(),
            }
        } else {
            // SPA id 0: the pointer isn't on this stream.
            CursorMeta {
                id: 0,
                position: (0, 0),
                hotspot: (0, 0),
                bitmap_offset: 0,
                bitmap: None,
            }
        };
        RawFrameData {
            data: Vec::new(),
            width: None,
            height: None,
            stride: None,
            format: None,
            monitor_index: Some(monitor_index),
            cursor: Some(cursor),
        }
    }
}

/// Premultiplied ARGB8888 (B,G,R,A in memory) to straight alpha, as the RDP pointer
/// wants it. `None` when every pixel is transparent: the pointer is hidden.
fn straight_alpha(premultiplied: &[u8]) -> Option<Vec<u8>> {
    let mut straight = Vec::with_capacity(premultiplied.len());
    let mut visible = false;
    for p in premultiplied.as_chunks::<4>().0 {
        let a = p[3];
        if a == 0 {
            straight.extend_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        visible = true;
        let un = |c: u8| {
            u8::try_from(((u32::from(c) * 255 + u32::from(a) / 2) / u32::from(a)).min(255))
                .unwrap_or(u8::MAX)
        };
        straight.extend_from_slice(&[un(p[0]), un(p[1]), un(p[2]), a]);
    }
    visible.then_some(straight)
}

fn run(
    tx: &SyncSender<RawFrameData>,
    output_name: Option<u32>,
    monitor_index: u32,
    stop: &AtomicBool,
) -> Result<(), String> {
    let conn = Connection::connect_to_env().map_err(|e| format!("connect: {e}"))?;
    let (globals, mut queue) =
        registry_queue_init::<State>(&conn).map_err(|e| format!("registry: {e}"))?;
    let qh = queue.handle();
    let shm: wl_shm::WlShm = globals
        .bind(&qh, 1..=1, ())
        .map_err(|e| format!("wl_shm: {e}"))?;
    let seat: wl_seat::WlSeat = globals
        .bind(&qh, 1..=7, ())
        .map_err(|e| format!("wl_seat: {e}"))?;
    let source_mgr: ext_output_image_capture_source_manager_v1::ExtOutputImageCaptureSourceManagerV1 =
        globals
            .bind(&qh, 1..=1, ())
            .map_err(|e| format!("ext_output_image_capture_source_manager_v1: {e}"))?;
    let copy_mgr: ext_image_copy_capture_manager_v1::ExtImageCopyCaptureManagerV1 = globals
        .bind(&qh, 1..=1, ())
        .map_err(|e| format!("ext_image_copy_capture_manager_v1: {e}"))?;

    let outputs: Vec<(u32, u32)> = globals.contents().with_list(|list| {
        list.iter()
            .filter(|g| g.interface == "wl_output")
            .map(|g| (g.name, g.version))
            .collect()
    });
    let (name, version) = output_name
        .and_then(|n| outputs.iter().copied().find(|(g, _)| *g == n))
        .or_else(|| outputs.first().copied())
        .ok_or("no wl_output")?;
    let output: wl_output::WlOutput = globals.registry().bind(name, version.min(4), &qh, ());

    let pointer = seat.get_pointer(&qh, ());
    let source = source_mgr.create_source(&output, &qh, ());
    let cursor = copy_mgr.create_pointer_cursor_session(&source, &pointer, &qh, ());
    let now = Instant::now();
    let mut state = State {
        shm,
        session: None,
        size: (0, 0),
        format: None,
        buf: None,
        want_capture: false,
        next_due: now,
        on_output: false,
        position: (0, 0),
        hotspot: (0, 0),
        shape: None,
        shape_id: 0,
        dirty: false,
        stopped: false,
    };
    state.session = Some(cursor.get_capture_session(&qh, ()));
    info!(
        "cosmic-cursor: pointer cursor session started on wl_output {name} (stream {monitor_index})"
    );

    let mut last_sent = Instant::now();
    let mut last_send_any = Instant::now();
    while !stop.load(Ordering::Acquire) && !state.stopped {
        queue
            .dispatch_pending(&mut state)
            .map_err(|e| format!("dispatch: {e}"))?;
        queue.flush().map_err(|e| format!("flush: {e}"))?;

        let now = Instant::now();
        let mut wait = Duration::from_millis(250);
        if state.want_capture {
            wait = wait.min(state.next_due.saturating_duration_since(now));
        }
        if let Some(guard) = queue.prepare_read() {
            let mut pfd = libc::pollfd {
                fd: guard.connection_fd().as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: one valid pollfd.
            // Round up: a truncated sub-millisecond remainder became poll(0) and busy-spun.
            let ms = wait.as_micros().div_ceil(1000) as libc::c_int;
            let n = unsafe { libc::poll(&raw mut pfd, 1, ms) };
            if n > 0 {
                guard.read().map_err(|e| format!("read: {e}"))?;
            }
        }
        queue
            .dispatch_pending(&mut state)
            .map_err(|e| format!("dispatch: {e}"))?;

        if state.want_capture && Instant::now() >= state.next_due {
            state.want_capture = false;
            state.capture(&qh);
        }

        // Coalesce position/shape changes to at most one update per poll interval.
        let heartbeat_due = last_send_any.elapsed() >= HEARTBEAT && state.shape.is_some();
        if (state.dirty && last_sent.elapsed() >= POLL_INTERVAL) || heartbeat_due {
            state.dirty = false;
            last_sent = Instant::now();
            last_send_any = last_sent;
            if tx.send(state.update(monitor_index)).is_err() {
                info!("cosmic-cursor: frame channel closed, stopping");
                break;
            }
        }
    }
    cursor.destroy();
    source.destroy();
    pointer.release();
    Ok(())
}

impl Dispatch<cursor_session::ExtImageCopyCaptureCursorSessionV1, ()> for State {
    fn event(
        s: &mut Self,
        _: &cursor_session::ExtImageCopyCaptureCursorSessionV1,
        e: cursor_session::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match e {
            cursor_session::Event::Enter => {
                s.on_output = true;
                s.dirty = true;
            }
            cursor_session::Event::Leave => {
                s.on_output = false;
                s.dirty = true;
            }
            cursor_session::Event::Position { x, y } => {
                // Kept for the next update, but not a reason to send one: the
                // client draws the pointer where its own mouse is. Sending every
                // move (up to 60/s) only loaded the display update path.
                s.position = (x, y);
            }
            cursor_session::Event::Hotspot { x, y } => {
                s.hotspot = (x, y);
                s.dirty = true;
            }
            _ => {}
        }
    }
}

impl Dispatch<session_v1::ExtImageCopyCaptureSessionV1, ()> for State {
    fn event(
        s: &mut Self,
        _: &session_v1::ExtImageCopyCaptureSessionV1,
        e: session_v1::Event,
        (): &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match e {
            session_v1::Event::BufferSize { width, height } => s.size = (width, height),
            session_v1::Event::ShmFormat { format } => {
                if let WEnum::Value(f) = format
                    && (s.format.is_none() || f == wl_shm::Format::Argb8888)
                {
                    s.format = Some(f);
                }
            }
            session_v1::Event::Done => {
                let needs_alloc = s.buf.as_ref().is_none_or(|b| (b.width, b.height) != s.size);
                if needs_alloc && let Err(e) = s.alloc(qh) {
                    warn!("cosmic-cursor: {e}");
                    s.stopped = true;
                    return;
                }
                if s.buf.is_some() {
                    s.capture(qh);
                } else {
                    // A zero-size cursor: nothing to show.
                    s.shape = Some(CursorBitmap {
                        format: VideoFormat::BGRA.as_raw(),
                        width: 0,
                        height: 0,
                        stride: 0,
                        pixels: Vec::new(),
                    });
                    s.dirty = true;
                }
            }
            session_v1::Event::Stopped => {
                info!("cosmic-cursor: compositor stopped the cursor session");
                s.stopped = true;
            }
            _ => {}
        }
    }
}

impl Dispatch<frame_v1::ExtImageCopyCaptureFrameV1, ()> for State {
    fn event(
        s: &mut Self,
        frame: &frame_v1::ExtImageCopyCaptureFrameV1,
        e: frame_v1::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match e {
            frame_v1::Event::Ready => {
                frame.destroy();
                s.take_image();
                s.schedule();
            }
            frame_v1::Event::Failed { reason } => {
                frame.destroy();
                debug!("cosmic-cursor: frame failed: {reason:?}");
                // buffer_constraints: a new size/format follows with `done`, which recaptures.
                if !matches!(
                    reason,
                    WEnum::Value(frame_v1::FailureReason::BufferConstraints)
                ) {
                    s.schedule();
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for State {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

delegate_noop!(State: ignore wl_shm::WlShm);
delegate_noop!(State: ignore wl_seat::WlSeat);
delegate_noop!(State: ignore wl_pointer::WlPointer);
delegate_noop!(State: ignore wl_buffer::WlBuffer);
delegate_noop!(State: ignore wl_output::WlOutput);
delegate_noop!(State: wl_shm_pool::WlShmPool);
delegate_noop!(State: ext_output_image_capture_source_manager_v1::ExtOutputImageCaptureSourceManagerV1);
delegate_noop!(State: ext_image_capture_source_v1::ExtImageCaptureSourceV1);
delegate_noop!(State: ext_image_copy_capture_manager_v1::ExtImageCopyCaptureManagerV1);

#[cfg(test)]
mod tests {
    use super::straight_alpha;

    #[test]
    fn fully_transparent_is_hidden() {
        assert_eq!(straight_alpha(&[0; 16]), None);
    }

    #[test]
    fn opaque_pixels_are_unchanged() {
        let px = [10, 20, 30, 255, 0, 0, 0, 255];
        assert_eq!(straight_alpha(&px), Some(px.to_vec()));
    }

    #[test]
    fn premultiplied_colour_is_divided_by_alpha() {
        // 50% white premultiplied is (128,128,128,128): straight it's white at 128.
        let straight = straight_alpha(&[128, 128, 128, 128, 0, 0, 0, 0]).expect("visible");
        assert_eq!(straight, [255, 255, 255, 128, 0, 0, 0, 0]);
        // A channel above alpha (invalid premultiplied input) saturates.
        assert_eq!(straight_alpha(&[200, 0, 0, 100]).expect("visible")[0], 255);
    }
}
