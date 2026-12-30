import {useEffect, useState} from "react";
import {api} from "@/lib/api";
import {matchItem, namedMatch, similarity, type ClassVote, type Example} from "@/lib/liveMatch";

export type Crop = {vector: number[]; previous?: number[]; prediction?: ClassVote; priorPrediction?: ClassVote};

export default function ItemMatcher({crop}: {crop: Crop}) {
  const [examples, save] = useState<Example[]>([]);
  const [name, setName] = useState("");
  const [notice, explain] = useState("");
  const [classes, setClasses] = useState<string[]>([]);
  useEffect(() => {
    const controller = new AbortController();
    api<{class_names: string[]}>("/models/resnet50", {signal: controller.signal})
      .then(data => setClasses(data.class_names)).catch(() => setClasses([]));
    return () => controller.abort();
  }, []);
  const target = classes.find(label => label.toLowerCase() === name.trim().toLowerCase());
  const direct = !examples.length && target && namedMatch(target, crop.priorPrediction, crop.prediction);
  const names = Array.from(new Set(examples.map(e => e.name)));
  const count = (key: string) => examples.filter(e => e.name === key).length;
  const ready = count("") > 0 && names.some(key => key && count(key) >= 3);
  const match = ready && matchItem(crop.vector, examples);
  const prior = crop.previous && matchItem(crop.previous, examples);
  const confirmed = match && prior && match.name === prior.name ? match : null;

  const selected = names.find(n => n.toLowerCase() === name.trim().toLowerCase());
  const saved = selected ? count(selected) : 0;

  function add(label: string) {
    const key = names.find(n => n.toLowerCase() === label.toLowerCase()) ?? label;
    if (count(key) >= 8 || (!names.includes(key) && key && names.filter(Boolean).length >= 6)) {
      explain("Limit reached. Keep up to six items and eight views per group.");
      return;
    }
    if (examples.some(e => similarity(e.vector, crop.vector) > 0.99999)) {
      explain("This view is already saved. Try another angle.");
      return;
    }
    save([...examples, {name: key, vector: crop.vector}]);
    explain("Saved the current center view.");
  }

  return <section className="panel stack" aria-label="Item examples">
    <h2>{confirmed ? "Possible match · " + confirmed.name :
      direct ? "Possible match · " + target :
      ready ? "No clear match" : "Identify a single item"}</h2>
    {confirmed && <p>Visual similarity {confirmed.similarity.toFixed(3)} · This score measures resemblance, not certainty.</p>}
    <div className="row">
      <label>Item name<input className="input" id="live-item-name" name="item_name" value={name}
        onChange={e => { setName(e.target.value); explain(""); }}
        placeholder="Sunscreen or headset" maxLength={60} autoComplete="off" /></label>
      <button className="btn btn-secondary" onClick={() => add("")}>Save background or negative</button>
      <button className="btn" disabled={!name.trim() || !count("")} onClick={() => add(name.trim())}>Save item view</button>
    </div>
    {!examples.length && (target ?
      <p className="item-guidance" aria-live="polite">{direct ?
        "ResNet-50 ranked your item first in two consecutive views. This is a visual estimate." :
        "Looking for " + target + ". Center the item with room around its edges and hold it steady. No clear match yet."}</p> :
      <p className="item-guidance">{name.trim() && classes.length ?
        "This name needs examples. " : "Enter an item name to check for a built-in label. "}
        To teach a personal item, remove it from view and save the empty background first.</p>)}
    {count("") > 0 && <p className="item-guidance">{saved < 3 ?
      "Center one item and save three different angles under the same name. " + saved + " of 3 saved." :
      "Try a new angle or enter another name to teach another item."} Save confusing objects as negatives.</p>}
    <p aria-live="polite">{notice}</p>
    {names.map(key => <div key={key} className="row">
      <span>{key || "Background / negatives"} · {count(key)} views</span>
      {key && <button className="btn btn-secondary" onClick={() => setName(key)}>Select {key}</button>}
      <button className="btn btn-secondary" aria-label={"Remove " + (key || "negatives")} onClick={() => {
        save(examples.filter(e => e.name !== key));
        explain("Examples removed.");
      }}>Remove</button>
    </div>)}
    <p className="muted">Examples stay in this tab until you stop or leave. Similar objects, hands and changing backgrounds can confuse this comparison.</p>
  </section>;
}
