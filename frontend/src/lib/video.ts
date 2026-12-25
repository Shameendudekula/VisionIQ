function event(video: HTMLVideoElement, name: string) {
  return new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => finish(false), 12000);
    const loaded = () => finish(true), failed = () => finish(false);
    function finish(ok: boolean) {
      clearTimeout(timer);
      video.removeEventListener(name, loaded);
      video.removeEventListener("error", failed);
      if (ok)
        resolve();
      else
        reject(Error("Cannot decode this clip. Check format and duration."));
    }
    video.addEventListener(name, loaded);
    video.addEventListener("error", failed);
  });
}
export async function samples(file: File, fps: number, status: (s: string) => void) {
  const video = document.createElement("video"),
    body = new FormData(),
    canvas = document.createElement("canvas");
  video.muted = true;
  video.preload = "auto";
  video.src = URL.createObjectURL(file);
  try {
    await event(video, "loadedmetadata");
    // Browser MediaRecorder streams may omit WebM duration. Seek to EOF to discover it.
    if (!Number.isFinite(video.duration)) {
      const end = event(video, "seeked");
      video.currentTime = 1e7;
      await end;
    }
    if (!Number.isFinite(video.duration) || video.duration <= 0 || video.duration > 60 || video.videoWidth * video.videoHeight > 8294400)
      throw Error("Choose a clip up to 60 seconds and 4K.");
    const count = Math.ceil(video.duration * fps);
    if (count > 60)
      throw Error("Lower the sampling rate to stay within 60 frames.");
    const scale = Math.min(1, 960 / video.videoWidth, 720 / video.videoHeight);
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    body.append("filename", file.name);
    body.append("duration", String(video.duration));
    for (let i = 0; i < count; i++) {
      status("Sampling frame " + (i + 1) + " of " + count);
      const ready = event(video, "seeked");
      video.currentTime = i * video.duration / count;
      await ready;
      body.append("times",String(video.currentTime));
      canvas.getContext("2d")!.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(b => b ? resolve(b) : reject(Error("Frame encoding failed")), "image/jpeg", .94));
      body.append("frames", blob, i + ".jpg");
    }
    return body;
  }
  finally {
    URL.revokeObjectURL(video.src);
    video.removeAttribute("src");
    video.load();
  }
}
