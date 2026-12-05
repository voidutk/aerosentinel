/**
 * Site configuration: the one place to change links and the airliner model.
 *
 * DEMO_URL: the Fleet Control Room (Hugging Face Space). Until it is set, it stays at the
 * placeholder below and every "Open demo" button points to the README's deploy section;
 * `npm run build` prints a warning.
 */
export const DEMO_URL_PLACEHOLDER = "PLACEHOLDER_HF_SPACE_URL";

export const config = {
  /** Set this after deploying the HF Space, e.g. "https://huggingface.co/spaces/<user>/aerosentinel". */
  DEMO_URL: DEMO_URL_PLACEHOLDER as string,
  REPO_URL: "https://github.com/voidutk/aerosentinel",
  /** Optional: path under site/public/ to a CC0 airliner .glb, drawn in the same line-art style. */
  AIRLINER_GLB: null as string | null,
  /** Credit line shown under the airliner when AIRLINER_GLB is set (author, source, licence). */
  AIRLINER_CREDIT: null as string | null,
};

/** Where demo buttons point: the Space, or the README's deploy section until it exists. */
export function demoHref(): string {
  return config.DEMO_URL === DEMO_URL_PLACEHOLDER
    ? `${config.REPO_URL}#deploy-the-dashboard-to-hugging-face-spaces`
    : config.DEMO_URL;
}
