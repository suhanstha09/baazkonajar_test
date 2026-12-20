/**
 * Single-feed AI tracking.
 *
 * On-device detection runs ONLY on the 192.168.1.64 camera
 * (`hik_05_cam_192_168_1_64`). One feed means the GPU budget, the
 * scheduler, and the tracker all serve a single video, so that feed gets
 * the fastest updates and the best accuracy while memory stays flat no
 * matter how many other cameras are on screen.
 */
export const TRACKING_CAMERA_ID = 'hik_05_cam_192_168_1_64';

/** Human label shown in the UI wherever tracking is mentioned. */
export const TRACKING_CAMERA_IP = '192.168.1.64';

export function isTrackingCamera(cameraId: string): boolean {
  return cameraId === TRACKING_CAMERA_ID;
}
