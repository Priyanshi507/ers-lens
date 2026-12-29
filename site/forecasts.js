const SCHEMA = 1;
const RAW = "https://raw.githubusercontent.com/Priyanshi507/ers-lens/main/predictions";
const YEARS = [2027, 2026];

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const pct = (p) => `${Math.round(p * 100)}%`;
const day = (iso) => new Date(iso).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "UTC" }) + " UTC";

async function season(year) {
  const res = await fetch(`${RAW}/${year}/index.json`, { cache: "no-store" });
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`predictions for ${year}: HTTP ${res.status}`);
  const data = await res.json();
  if (data.schema !== SCHEMA) throw new Error(`predictions for ${year} are version ${data.schema}, this page reads ${SCHEMA}`);
  return data;
}

function state(r) {
  if (r.status === "dropped") return ["not called", r.reason || "dropped"];
  if (r.closed) return ["closed, not judged", r.closed.reason];
  if (r.judged_utc === undefined) return ["waiting for the race", ""];
  return [r.right ? "right" : "wrong", ""];
}

function row(r) {
  const c = r.calibrated;
  const [verdict, why] = state(r);
  const range = c ? `${c.size_kmh} km/h <span class="sub">80% range ${c.size_80_kmh[0]}–${c.size_80_kmh[1] ?? "∞"}</span>` : `<span class="sub">not published for this race</span>`;
  const chance = c ? pct(c.p_clip) : `<span class="sub">—</span>`;
  const real = r.judged_utc === undefined ? `<span class="sub">—</span>`
    : `${r.real_clip_share >= 0.5 ? "clipped" : "did not clip"} <span class="sub">${pct(r.real_clip_share)} of ${r.real_clean_laps} laps, median drop ${r.real_drop_kmh_median} km/h${r.inside_80 === undefined ? "" : r.inside_80 ? ", inside range" : ", outside range"}</span>`;
  const note = r.note ? `<span class="sub">${esc(r.note.split(";")[0])}</span>` : "";
  return `<tr><th scope="row">${esc(r.event.replace(" Grand Prix", ""))}<span class="sub">called ${day(r.made_utc)}</span>${note}</th>
    <td>${r.status === "dropped" ? "—" : esc(r.call)}<span class="sub">model ${r.model_drop_kmh ?? "—"} km/h</span></td>
    <td>${chance}</td><td>${range}</td><td>${real}</td>
    <td class="verdict-${verdict.split(" ")[0].replace(",", "")}">${esc(verdict)}${why ? `<span class="sub">${esc(why)}</span>` : ""}</td></tr>`;
}

function table(data) {
  const head = `<thead><tr><th>Race</th><th>Call</th><th>Chance of clipping</th><th>Expected drop</th><th>Real cars</th><th>Verdict</th></tr></thead>`;
  return `<h3>${data.year}</h3><div class="table-wrap"><table class="verdict-table">${head}<tbody>${data.races.map(row).join("")}</tbody></table></div>`;
}

function render(seasons) {
  const races = seasons.flatMap((s) => s.races);
  const judged = races.filter((r) => r.judged_utc !== undefined && !r.closed);
  const right = judged.filter((r) => r.right).length;
  const ranged = judged.filter((r) => r.inside_80 !== undefined);
  const open = races.filter((r) => r.status === "predicted" && r.judged_utc === undefined && !r.closed);
  $("answer-main").innerHTML = judged.length
    ? `<strong>${right} of ${judged.length}</strong> calls right, each made before its race's data was opened.`
    : "No race has been judged yet.";
  $("answer-detail").textContent = open.length
    ? `Waiting for the race: ${open.map((r) => r.event).join(", ")}.`
    : "The next call is published after the next qualifying session.";
  const stat = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`;
  $("stats").innerHTML = stat("Races called", races.filter((r) => r.status === "predicted").length)
    + stat("Judged", judged.length) + stat("Calls right", right)
    + stat("Inside the 80% range", ranged.length ? `${ranged.filter((r) => r.inside_80).length} of ${ranged.length}` : "none yet");
  $("seasons").innerHTML = seasons.map(table).join("")
    + (seasons.some((s) => s.year === 2027) ? "" : `<p class="note">2027: no race called yet. The first call comes after qualifying for the season opener.</p>`);
}

Promise.all(YEARS.map(season))
  .then((all) => render(all.filter(Boolean)))
  .catch((e) => {
    $("answer-main").innerHTML = `<span class="error">The forecasts could not be loaded (${esc(e.message)}).</span>`;
    $("answer-detail").innerHTML = `They are also in <a href="https://github.com/Priyanshi507/ers-lens/tree/main/predictions">the repository</a>.`;
  });
