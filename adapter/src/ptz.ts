import { Onvif } from 'onvif';

export interface PtzTarget {
  host: string;
  port: number;
  username: string;
  password: string;
  channel?: number;
  profile?: string;
}

export interface PtzProfileRef {
  token: string;
  name: string;
}

function channelNumber(text: string): number | null {
  const match = /(?:^|[^\d])(\d{1,3})(?:[^\d]|$)/.exec(text);
  if (!match) {
    return null;
  }
  return Number(match[1]);
}

/**
 * Pick the ONVIF media profile for a camera. An explicit token always wins.
 * Otherwise prefer a profile whose name/token carries the channel number,
 * then fall back to positional order (channel N → Nth profile).
 */
export function selectProfileToken(
  profiles: PtzProfileRef[],
  channel: number | undefined,
  explicit: string | undefined,
): string {
  if (explicit) {
    const found = profiles.find((profile) => profile.token === explicit);
    if (!found) {
      const available = profiles.map((profile) => profile.token).join(', ');
      throw new Error(
        `ONVIF profile "${explicit}" not found. Available: ${available || 'none'}`,
      );
    }
    return found.token;
  }

  if (profiles.length === 0) {
    throw new Error('ONVIF device reported no media profiles.');
  }

  if (channel !== undefined) {
    const byName = profiles.find(
      (profile) =>
        channelNumber(profile.name) === channel ||
        channelNumber(profile.token) === channel,
    );
    if (byName) {
      return byName.token;
    }
    if (channel >= 1 && channel <= profiles.length) {
      return profiles[channel - 1].token;
    }
    const available = profiles
      .map((profile) => `${profile.token} (${profile.name})`)
      .join(', ');
    throw new Error(
      `No ONVIF profile matches channel ${channel}. Available: ${available}. ` +
        'Set an explicit profile token in the camera config.',
    );
  }

  return profiles[0].token;
}

async function withDevice<T>(
  target: PtzTarget,
  run: (onvif: Onvif) => Promise<T>,
): Promise<T> {
  const onvif = new Onvif({
    hostname: target.host,
    port: target.port,
    username: target.username,
    password: target.password,
    timeout: 8000,
  });

  try {
    await onvif.connect();
    return await run(onvif);
  } finally {
    await onvif.close().catch(() => {
      // Best effort: the command already completed or failed.
    });
  }
}

async function resolveProfile(
  onvif: Onvif,
  target: PtzTarget,
): Promise<string> {
  const profiles = await onvif.media.getProfiles();
  return selectProfileToken(
    profiles.map((profile) => ({
      token: profile.token,
      name: profile.name,
    })),
    target.channel,
    target.profile,
  );
}

function clampVelocity(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.min(1, Math.max(-1, value));
}

/**
 * Start a continuous pan/tilt/zoom move. Velocities are -1..1. The move
 * auto-stops after a few seconds even if the matching stop is lost.
 */
export async function ptzMove(
  target: PtzTarget,
  pan: number,
  tilt: number,
  zoom: number,
): Promise<{ profile: string }> {
  return withDevice(target, async (onvif) => {
    const profileToken = await resolveProfile(onvif, target);
    await onvif.ptz.continuousMove({
      profileToken,
      velocity: {
        panTilt: { x: clampVelocity(pan), y: clampVelocity(tilt) },
        ...(zoom !== 0 ? { zoom: { x: clampVelocity(zoom) } } : {}),
      },
      timeout: 'PT3S',
    });
    return { profile: profileToken };
  });
}

export async function ptzStop(target: PtzTarget): Promise<{ profile: string }> {
  return withDevice(target, async (onvif) => {
    const profileToken = await resolveProfile(onvif, target);
    await onvif.ptz.stop({ profileToken });
    return { profile: profileToken };
  });
}
