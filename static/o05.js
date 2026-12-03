/* O05 cuvette-window rotation work-card panel for BeadRadiance. */
(() => {
  const $ = id => document.getElementById(id);
  const status = (message, invalid = false) => {
    const el = $('o05Status');
    if (!el) return;
    el.textContent = message;
    el.classList.toggle('invalid', invalid);
  };
  async function api(path, options) {
    const response = await fetch(path, options);
    const answer = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(answer.error || `Request returned ${response.status}`);
    return answer;
  }
  const post = payload => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
  const num = (value, digits = 4) => (value === null || value === undefined ? '—' : typeof value === 'number' ? value.toFixed(digits) : String(value));

  let finding = null;

  function card(label, value) {
    const box = document.createElement('div');
    box.className = 'metric';
    const strong = document.createElement('strong');
    strong.textContent = value;
    const span = document.createElement('span');
    span.textContent = label;
    box.append(strong, span);
    return box;
  }

  function render(doc) {
    finding = doc;
    const decision = doc.shift_decision || {};
    const optical = decision.selected_optical || {};
    const M = optical.M || {};
    const F = optical.F || {};
    const flow = decision.selected_flow_gate || {};
    const other = decision.other_window || {};
    const cards = [
      ['Selected real ring', decision.selected_ring || '—'],
      ['Ring encoder angle', decision.selected_encoder_rotation_deg === null || decision.selected_encoder_rotation_deg === undefined ? '—' : `${num(decision.selected_encoder_rotation_deg, 1)}°`],
      ['Window · deliverable', decision.selected_window ? `${decision.selected_window} · ${decision.deliverable_use_zh || decision.deliverable_use || ''}` : '—'],
      ['Station adoption', decision.station_adoption || '—'],
      ['Instrument fixed F |F|', num(F.magnitude)],
      ['Material M |M|', num(M.magnitude)],
      ['True material axis arg(M)/2', optical.material_axis_deg === null || optical.material_axis_deg === undefined ? 'not evidenced' : `${num(optical.material_axis_deg, 2)}°`],
      ['Confirmed receiving rate', flow.confirmed_rate_mg_s ? `${num(flow.confirmed_rate_mg_s, 3)} mg/s` : (flow.status || '—')],
      ['Other window status', other.window ? `${other.window}/${other.ring} · ${other.optical_status || '—'}` : '—'],
    ];
    $('o05Cards').replaceChildren(...cards.map(([label, value]) => card(label, value)));
    $('o05Report').textContent = JSON.stringify(doc, null, 2);
    $('o05Save').disabled = false;
  }

  async function refreshSaved(selectId) {
    try {
      const answer = await api('/api/o05/findings');
      const select = $('o05Saved');
      const rows = answer.findings || [];
      select.replaceChildren(...(rows.length
        ? rows.map(row => new Option(`${row.id} · ${row.selected_ring || '—'} · ${row.station_adoption || '—'}`, row.id))
        : [new Option('No saved O05 findings', '')]));
      if (selectId && [...select.options].some(o => o.value === selectId)) select.value = selectId;
      $('o05Reopen').disabled = !select.value;
    } catch (error) {
      $('o05Reopen').disabled = true;
    }
  }

  async function loadWorkcard() {
    try {
      const card = await api('/api/o05/workcard');
      $('o05Status').textContent = `Inputs: ${card.inputs_directory} · ${card.inventory.length} originals · scale CSV ${card.scale_csv_present ? 'present' : 'missing'}`;
    } catch (error) {
      status(`O05 inputs unavailable: ${error.message}`, true);
    }
  }

  $('o05Run').addEventListener('click', async () => {
    $('o05Run').disabled = true;
    status('Separating F and M across the O05 originals…');
    try {
      const select = $('o05Select').value || null;
      const doc = await api('/api/o05/evaluate', post({ select }));
      render(doc);
      const d = doc.shift_decision || {};
      status(`Comparison ready: selected ${d.selected_ring || '—'} (${d.deliverable_use || '—'}), adoption ${d.station_adoption}.`);
    } catch (error) {
      status(error.message, true);
    } finally {
      $('o05Run').disabled = false;
    }
  });

  $('o05Save').addEventListener('click', async () => {
    if (!finding) return;
    $('o05Save').disabled = true;
    try {
      const saved = await api('/api/o05/save', post({ finding }));
      await refreshSaved(saved.id);
      $('o05Saved').value = saved.id;
      status(`O05 Save finding stored as ${saved.id}.`);
    } catch (error) {
      status(error.message, true);
      $('o05Save').disabled = false;
    }
  });

  $('o05Reopen').addEventListener('click', async () => {
    const id = $('o05Saved').value;
    if (!id) return;
    try {
      const doc = await api(`/api/o05/findings/${encodeURIComponent(id)}`);
      render(doc);
      status(`Reopened saved O05 finding ${id}.`);
    } catch (error) {
      status(error.message, true);
    }
  });

  loadWorkcard();
  refreshSaved();
})();
