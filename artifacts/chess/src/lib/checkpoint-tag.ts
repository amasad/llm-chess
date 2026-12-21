/** Short, unique-ish tag for a checkpoint, derived from its registry id.
 *
 * Registry ids look like `mixf2_sft-ac642915` — the part before the trailing
 * `-<hex hash>` (e.g. `mixf2_sft`) names the run/stage and is what humans use
 * to tell near-identical labels apart (mixf vs mixf2 vs mixf3 vs mixe all
 * share almost the same descriptive label). If the id has no hash suffix,
 * the whole id is the tag.
 */
export function checkpointTag(id: string): string {
  const m = /^(.*?)-[0-9a-f]{6,}$/i.exec(id);
  return m ? m[1] : id;
}
