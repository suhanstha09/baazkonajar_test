export function resolveMediaUrl(url: string): string {
  if (typeof window === 'undefined') {
    return url;
  }

  try {
    const parsed = new URL(url);
    if (parsed.hostname === 'localhost' || parsed.hostname === '127.0.0.1') {
      parsed.hostname = window.location.hostname;
    }
    return parsed.toString();
  } catch {
    return url;
  }
}

let hevcSupport: boolean | null = null;

/**
 * Best-effort check for HEVC playback through MSE. Chrome/Edge can return true
 * when the OS has an HEVC decoder; Safari handles HEVC through native HLS.
 */
export function canPlayHevc(): boolean {
  if (typeof window === 'undefined') {
    return false;
  }

  if (hevcSupport !== null) {
    return hevcSupport;
  }

  const candidates = [
    'video/mp4; codecs="hvc1.1.6.L150.0"',
    'video/mp4; codecs="hvc1.1.6.L123.B0"',
    'video/mp4; codecs="hvc1.1.6.L93.B0"',
    'video/mp4; codecs="hev1.1.6.L93.B0"',
    'video/mp4; codecs="hvc1"',
  ];

  hevcSupport =
    typeof MediaSource !== 'undefined' &&
    candidates.some((candidate) => MediaSource.isTypeSupported(candidate));

  return hevcSupport;
}

export function canPlayNativeHls(video: HTMLVideoElement): boolean {
  return video.canPlayType('application/vnd.apple.mpegurl') !== '';
}
