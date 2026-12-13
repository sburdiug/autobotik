(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const number = new Intl.NumberFormat('ru-RU', {minimumFractionDigits:2, maximumFractionDigits:4});
  const fmt = n => Number.isFinite(n) ? number.format(n) : '—';
  const clock = s => s?.match(/T(\d\d:\d\d:\d\d)/)?.[1] || '—';
  function voiceName(r) {
    if (r.source !== 'speech') return '';
    const number = /^(?:primary|speaker)_0([1-4])$/.exec(r.speaker);
    if (number) return 'Голос ' + number[1];
    if (r.speaker === 'single') return 'Один голос';
    if (r.speaker === 'mixed') return 'Несколько голосов';
    return r.speaker ? 'Голос не определён' : 'Без разделения';
  }
  const who = r => r.source === 'speech' ? 'Речь · ' + voiceName(r) +
    (r.speaker?.startsWith('primary_') ? ' · основной по длительности' : '') : r.sender || 'Чат';
  const names = {direct:'Обращение к боту',direct_question:'Прямой вопрос',question:'Вопрос',open_question:'Открытый вопрос',
    reaction:'Реакция',related_fact:'Связанный факт',new_detail:'Новая деталь',paste_repeat:'Повтор фразы',emote_repeat:'Повтор эмоута'};
  const actions = {wait:'Подождать',skip:'Пропустить',respond:'Ответить',answer:'Ответить',clarify:'Уточнить',react:'Отреагировать'};
  const modes = {watch:'Наблюдать',train:'Для обучения',blocked:'Запрещён'};
  const voiceModes = {off:'Только чат',basic:'Обычная речь',speakers:'По голосам · AutoEar'};
  const kinds = {time:'Вопрос о времени',quantity:'Вопрос о количестве',cause:'Вопрос о причине',open:'Открытый вопрос',
    polar:'Вопрос «да или нет»',reaction:'Короткая реакция',statement:'Сообщение',greeting:'Приветствие',
    uncertain:'Неоднозначная речь',reply:'Ответ в ветке',playback:'Просьба об управлении эфиром',paste:'Повтор фразы',emote:'Волна эмоутов'};
  const targets = {bot:'к боту',chat:'в общий чат',other:'другому участнику',personal:'вероятно, ведущему',speech:'из эфира'};
  const tones = {frustration:'раздражение',approval:'одобрение',amusement:'веселье'};
  const describe = d => [kinds[d.kind],targets[d.recipient]].filter(Boolean).join(' · ');
  const views = ['air','channels','compare','lab','profiles'];
  let view = 'air', source = 'demo', position = null, paused = false, filter = 'all', thread = null, picked = null;
  let state = {channels:[],archives:[]}, data = null, snapshot = null, events = new Map(), parts = [];
  let version = 0, polling = false, changing = false;
  const live = () => source.startsWith('live:');
  const fixed = () => /^(snapshot|profile):/.test(source);
  const channel = () => state.channels.find(c => 'live:' + c.name === source);

  const root = document.documentElement;
  const looks = [...document.querySelectorAll('[data-look]')];
  const defaultLook = looks.find(b => b.dataset.look === root.dataset.design);
  function applyAppearance(design, theme) {
    const active = looks.find(b => b.dataset.look === design) || defaultLook;
    root.dataset.design = active.dataset.look;
    root.dataset.theme = theme === 'light' ? 'light' : 'dark';
    $('look-name').textContent = active.querySelector('span').firstChild.textContent;
    for (const b of looks) b.setAttribute('aria-pressed',String(b === active));
    $('theme').title = root.dataset.theme === 'dark' ? 'Светлая тема' : 'Тёмная тема';
    $('theme').setAttribute('aria-label',$('theme').title);
    const lab = $('bench').contentDocument?.documentElement;
    if (lab) Object.assign(lab.dataset,{design:root.dataset.design,theme:root.dataset.theme});
  }
  function setAppearance(design, theme) {
    const list = $('feed');
    const follow = list.scrollTop + list.clientHeight >= list.scrollHeight - 5;
    const top = list.getBoundingClientRect().top;
    const anchor = !follow && [...list.children].find(r => r.getBoundingClientRect().bottom > top);
    const offset = anchor && anchor.getBoundingClientRect().top - top;
    applyAppearance(design,theme);
    if (follow) list.scrollTop = list.scrollHeight;
    else if (anchor) list.scrollTop += anchor.getBoundingClientRect().top - list.getBoundingClientRect().top - offset;
    try { localStorage.setItem('autobotico.appearance',design + '/' + theme); } catch {}
  }
  let saved = '';
  try { saved = localStorage.getItem('autobotico.appearance') || ''; } catch {}
  applyAppearance(...saved.split('/'));
  $('bench').onload = () => applyAppearance(root.dataset.design,root.dataset.theme);
  $('theme').onclick = () => setAppearance(root.dataset.design,root.dataset.theme === 'dark' ? 'light' : 'dark');
  for (const b of looks) b.onclick = () => {
    setAppearance(b.dataset.look,root.dataset.theme);
    $('looks').open = false;
    $('looks').querySelector('summary').focus();
  };
  document.addEventListener('click', e => { if (!$('looks').contains(e.target)) $('looks').open = false; });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && $('looks').open) {
      $('looks').open = false;
      $('looks').querySelector('summary').focus();
    }
  });

  // Decorative ribbon. Its height does not represent the volume of a recording.
  for (let i = 0; i < 36; i++) {
    const t = i / 35, path = document.createElementNS('http://www.w3.org/2000/svg','path');
    path.setAttribute('d',`M0 ${84-23*t} C115 ${10+125*t} 135 ${152-180*t} 240 ${66+34*t}
      S${336-35*t} ${-33+144*t} 398 ${65-30*t} S519 ${32+126*t} 600 65`);
    path.setAttribute('opacity',0.28 + 0.62 * t);
    $('traces').append(path);
  }
  const spectrum = document.createElementNS('http://www.w3.org/2000/svg','path');
  const bars = [];
  for (let x = 5; x < 600; x += 6) {
    const peak = (center, width) => Math.exp(-(((x-center)/width)**2));
    const envelope = 18*peak(112,40) + 60*peak(224,51) + 34*peak(340,22) + 49*peak(413,43) + 10*peak(510,15);
    const h = 1.6 + envelope * (.33 + .67 * Math.abs(Math.sin(.11*x)*Math.cos(.043*x)));
    bars.push(`M${x} ${70-h}V${70+h}`);
  }
  spectrum.setAttribute('d',bars.join(''));
  $('bands').append(spectrum);
  for (let i=0; i<42; i++) {
    const t = i / 41, path = document.createElementNS('http://www.w3.org/2000/svg','path');
    path.setAttribute('d',`M${61+93*t} ${73-12*t} C${135+94*t} ${-78+119*t} ${359-94*t} ${198-44*t} ${494+34*t} ${89-45*t}
      C${585-38*t} ${-60+84*t} ${312-35*t} ${17-43*t} ${238+61*t} ${70+17*t}
      C${157+119*t} ${119+59*t} ${29+128*t} ${155-68*t} ${61+93*t} ${73-12*t}Z`);
    path.setAttribute('opacity',.38+.35*Math.cos(t*6.28));
    $('orbit').append(path);
  }

  function node(parent, tag, text, cls) {
    const n = document.createElement(tag);
    if (text != null) n.textContent = text;
    if (cls) n.className = cls;
    parent.append(n);
    return n;
  }
  function button(parent, text, cls, click) {
    const n = node(parent, 'button', text, cls);
    n.type = 'button';
    n.onclick = click;
    return n;
  }
  function warning(error) {
    $('warning').textContent = error?.message || '';
    $('warning').hidden = !error;
  }
  async function api(route, body) {
    const headers = {'X-Local-UI-Token':'LOCAL_UI_TOKEN'};
    const options = {headers, signal:AbortSignal.timeout(route === '/studio/draft' ? 75000 : 18000)};
    if (body !== undefined) {
      headers['Content-Type'] = 'application/json';
      Object.assign(options, {method:'POST', body:JSON.stringify(body)});
    }
    const response = await fetch(route, options);
    if (!response.ok) throw new Error(response.status === 403 ? 'Источник недоступен. Проверь разрешения канала или обнови страницу.' :
      response.status >= 500 ? 'Ошибка обработки на локальном сервере.' : await response.text());
    return response.json();
  }
  function setView(next) {
    version++;
    view = next;
    for (const id of views) $(id).hidden = id !== view;
    for (const b of document.querySelectorAll('[data-tab]')) {
      if (b.dataset.tab === view) b.setAttribute('aria-current','page');
      else b.removeAttribute('aria-current');
    }
    $('sources').hidden = !['air','compare'].includes(view);
    $('empty').hidden = true;
    if (next === 'lab' && !$('bench').hasAttribute('src')) $('bench').src = '/lab';
    if (next === 'compare' && live()) paused = true;
    if (next === 'air' || next === 'compare') void refresh();
    if (next === 'channels') showRoster();
  }
  function select(key, at=null, next='air') {
    resetComposer();
    source = key;
    $('speaker-filter').value = '';
    data = snapshot = picked = thread = null;
    filter = 'all';
    position = at;
    paused = false;
    $('speech').checked = true;
    $('supported').checked = false;
    $('threshold').value = 'balanced';
    $('review-result').textContent = '';
    updateSources();
    setView(next);
  }
  function updateSources() {
    const choices = state.channels.filter(c => c.running).map(c => ['live:' + c.name, 'Эфир · #' + c.name]);
    for (const id of state.archives) choices.push([id, archiveName(id)]);
    choices.push(['demo','Пример · Финал']);
    if (fixed()) choices.unshift([source, source.startsWith('profile:') ? 'Профиль · ' + source.slice(8) : 'Снимок со стенда']);
    const key = JSON.stringify(choices);
    if (key !== $('source').dataset.key) {
      $('source').replaceChildren(...choices.map(([id,text]) => new Option(text,id)));
      $('source').dataset.key = key;
    }
    $('source').value = source;
    $('channel-count').textContent = state.channels.filter(c => c.running).length + '/' + state.channels.length;
    $('channel-count').title = 'Активно / всего в списке';
  }
  function archiveName(id) {
    return id.replace(/^(.+)-(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)(\d\d).*$/, '#$1 · $4.$3.$2 · $5:$6:$7 UTC');
  }
  function permissionOptions(select, selected) {
    for (const [value,name] of Object.entries(modes)) select.add(new Option(name,value));
    select.value = selected;
  }
  function status(c) {
    const stream = c?.checked && ({online:'В эфире',offline:'Эфир недоступен',unknown:'Не удалось проверить эфир'}[c.stream]
      + ' на ' + clock(c.checked) + ' UTC');
    if (!c?.running) return c?.access === 'blocked' ? 'Подключение запрещено' : [stream,'Сбор выключен'].filter(Boolean).join(' · ');
    return [stream, c.connected ? 'IRC подключён' : 'Соединение с чатом…', c.chat + ' сообщ.', c.speech + ' сегм.',
      voiceModes[c.voice_mode], c.voice, c.last && 'Последнее событие ' + clock(c.last) + ' UTC', c.write_failed && 'Ошибка записи на диск'].filter(Boolean).join(' · ');
  }
  function showRoster() {
    const list = $('roster');
    list.replaceChildren();
    if (!state.channels.length) node(list,'p','Добавь первый канал в список. Подключение запускается отдельно.');
    for (const c of state.channels) {
      const row = node(list,'div',null,'panel pad row member');
      const info = node(row,'div');
      node(info,'strong','#' + c.name,'roster-title');
      node(info,'p',status(c),'small').dataset.status = c.name;
      const controls = node(row,'div',null,'row controls');
      const mode = node(controls,'select');
      permissionOptions(mode,c.access);
      mode.setAttribute('aria-label','Доступ для ' + c.name);
      mode.onchange = () => change({channel:c.name,action:'access',access:mode.value});
      if (c.access !== 'blocked') {
        const voice = node(controls,'select');
        voice.setAttribute('aria-label','Режим речи для ' + c.name);
        voice.setAttribute('aria-describedby','voice-help');
        for (const [value,name] of Object.entries(voiceModes)) {
          const unavailable = value === 'speakers' && !state.speakers_available;
          const option = new Option(unavailable ? 'AutoEar не настроен' : name,value);
          option.disabled = unavailable;
          voice.add(option);
        }
        voice.value = c.voice_mode;
        voice.onchange = () => change({channel:c.name,action:'voice',mode:voice.value});
      }
      if (!c.running && c.access !== 'blocked') button(controls,'Проверить эфир','outline',
        () => change({channel:c.name,action:'check'}));
      if (c.running) button(controls,'Открыть','main',() => select('live:' + c.name));
      if (c.access !== 'blocked') button(controls,c.running ? 'Остановить' : 'Наблюдать',c.running ? 'outline' : 'main',
        () => change({channel:c.name,action:c.running ? 'stop' : 'start'}));
    }
    $('archives').replaceChildren();
    if (!state.archives.length) node($('archives'),'span','Записей пока нет. Для сохранения выбери «Для обучения».','small');
    for (const id of state.archives) button($('archives'),archiveName(id),'archive',() => select(id));
  }
  async function change(body) {
    if (changing) return;
    changing = true;
    $('channels').inert = true;
    if (['start','check'].includes(body.action)) {
      const el = document.querySelector('[data-status="' + body.channel + '"]');
      if (el) el.textContent = 'Проверяю эфир…';
    }
    try {
      state = await api('/studio/channels',body);
      warning();
      $('channel-name').value = '';
      if (body.action === 'start' && state.channels.some(c => c.name === body.channel && c.running)) select('live:' + body.channel);
      else if ((live() && !channel()?.running) || (!live() && !fixed() && source !== 'demo' && !state.archives.includes(source))) {
        select('demo', null, view);
      }
    } catch (e) { warning(e); }
    finally { changing = false; $('channels').inert = false; updateSources(); showRoster(); }
  }

  function visibleThread(id) {
    const ids = new Set([id]);
    const edges = snapshot.analysis.thread_edges || [];
    for (let count = 0; count !== ids.size;) {
      count = ids.size;
      for (const edge of edges) {
        if (ids.has(edge.child_event_id) || ids.has(edge.parent_event_id)) {
          ids.add(edge.child_event_id); ids.add(edge.parent_event_id);
        }
      }
    }
    return ids;
  }
  function choose(id) {
    picked = id;
    if ($('speaker-filter').value && voiceName(events.get(id)) !== $('speaker-filter').value) $('speaker-filter').value = '';
    if (live() || source.startsWith('profile:')) { version++; paused = true; }
    if (thread && !thread.has(id)) thread = null;
    filter = 'all';
    $('review-result').textContent = '';
    buttons();
    feed(false);
    details();
    const item = [...$('feed').children].find(li => li.dataset.id === id);
    if (item) $('feed').scrollTop = item.offsetTop - $('feed').offsetTop - 60;
  }
  function feed(follow) {
    const a = snapshot.analysis, list = $('feed'), previous = list.scrollTop;
    const evidence = new Set(a.evidence_event_ids || []), sent = new Set(snapshot.llm_event_ids || []);
    const scores = new Map();
    for (const part of parts) {
      if (!scores.has(part.event_id)) scores.set(part.event_id,[]);
      scores.get(part.event_id).push(part);
    }
    const linked = new Set((a.thread_edges || []).flatMap(e => [e.parent_event_id,e.child_event_id]));
    const all = [...events.values()].sort((x,y) => (x.available_at || '').localeCompare(y.available_at || ''));
    const voices = [...new Set(all.map(voiceName).filter(Boolean))].sort();
    const chooser = $('speaker-filter');
    const selected = chooser.value;
    if (chooser.dataset.key !== voices.join(',')) {
      chooser.replaceChildren(new Option('Чат и все голоса',''),...voices.map(name => new Option(name,name)));
      chooser.value = voices.includes(selected) ? selected : '';
      chooser.dataset.key = voices.join(',');
    }
    chooser.hidden = !voices.length || voices.length === 1 && voices[0] === 'Без разделения';
    if (chooser.hidden) chooser.value = '';
    list.replaceChildren();
    $('thread-info').hidden = !thread;
    for (const btn of document.querySelectorAll('[data-filter]'))
      btn.setAttribute('aria-pressed',String(filter === btn.dataset.filter && !(filter === 'all' && chooser.value)));
    for (const event of all) {
      if (chooser.value && voiceName(event) !== chooser.value) continue;
      const id = event.id, focus = id === a.focus_event_id, factors = scores.get(id) || [];
      if (thread && !thread.has(id)) continue;
      if ((filter === 'focus' && !focus) || (filter === 'score' && !factors.length) ||
          (filter === 'window' && !event.in_window) || (filter === 'outside' && event.in_window)) continue;
      const item = node(list,'li');
      item.dataset.id = id;
      item.dataset.kind = focus ? 'focus' : factors.length ? 'score' : event.in_window ? 'window' : 'outside';
      item.classList.toggle('picked',id === picked);
      const voice = event.source === 'speech';
      item.classList.toggle('spoken',voice);
      const avatar = node(item,'span',voice ? '' : Array.from(who(event))[0].toUpperCase(),'avatar');
      avatar.setAttribute('aria-hidden','true');
      if (voice) avatar.append($('voice-glyph').content.cloneNode(true));
      const meta = node(item,'div',null,'meta');
      node(meta,'strong',who(event),voice ? 'voice' : '');
      node(meta,'time',clock(event.available_at || event.occurred_at));
      const tag = focus ? 'Цель' : factors.length ? 'Вклад' : event.in_window ? 'В окне' : 'Вне окна';
      node(meta,'span',tag + (factors.length ? '  +' + fmt(factors.reduce((s,p) => s+p.value,0)) : ''),'flag');
      button(item,event.text || 'Сброс контекста','line',() => choose(id));
      const badges = node(item,'div',null,'badges');
      for (const p of factors) node(badges,'span',(names[p.kind] || p.kind) + ' +' + fmt(p.value));
      if (sent.has(id)) node(badges,'span','В запросе');
      else if (evidence.has(id) && !factors.length) node(badges,'span','Контекст');
      if (event.excluded_reason) node(badges,'small',event.excluded_reason);
      if (linked.has(id) && !thread) button(badges,'Ветка','outline',() => {
        paused = true; thread = visibleThread(id); filter = 'all'; chooser.value = ''; buttons(); feed(false);
      });
      if (!badges.childElementCount) badges.remove();
    }
    if (!list.childElementCount) node(list,'li','В этом фильтре пока нет событий.','small');
    $('totals').textContent = all.filter(r => r.in_window).length + ' в окне · ' + all.length + ' в ленте';
    $('feed-note').textContent = chooser.value ? 'Фильтр меняет только ленту. Номера голосов приблизительны и могут меняться.' :
      position > 500 ? 'Лента последних 500 событий. Для более ранних передвинь ползунок.' :
      'Время получения в UTC. Нажми на реплику, чтобы разобрать её вклад.';
    list.scrollTop = follow ? list.scrollHeight : previous;
  }
  function details() {
    const item = events.get(picked);
    $('detail-card').hidden = !item;
    $('detail').replaceChildren();
    if (item) {
      node($('detail'),'p',who(item) + ' · ' + item.text);
      const message = snapshot.analysis.interpretation?.messages?.[picked];
      if (message) node($('detail'),'strong',describe(message));
      node($('detail'),'p',item.excluded_reason || (item.in_window ? 'Вошла в окно анализа.' : 'Вне окна.'));
      for (const p of parts.filter(p => p.event_id === picked)) {
        const math = [p.base,p.weight].every(Number.isFinite) ? fmt(p.base) + ' × ' + fmt(p.weight) + ' ≈ ' : '';
        node($('detail'),'div',(names[p.kind] || p.kind) + ' · ' + math + fmt(p.value),'good');
      }
      if (!parts.some(p => p.event_id === picked)) node($('detail'),'p','Прямого вклада в баллы нет.');
      if (item.source === 'speech') node($('detail'),'p','Окончание речи ' + clock(item.occurred_at) +
        (item.coverage == null ? '' : ' · Покрытие голосом ' + Math.round(100*item.coverage) + '%'));
      if (data.positions?.[picked]) button($('detail'),'Перейти к моменту получения','link',() => move(data.positions[picked]));
      if (data.positions?.[picked] && position > 1) {
        const test = button($('detail'),'Что без этой реплики?','outline',async () => {
          test.disabled = true;
          const output = node($('detail'),'p','Пересчитываю на тот же момент…');
          try {
            const without = await api('/studio/window',{...settings(),cursor:position,omit:data.positions[picked]});
            if (!output.isConnected) return;
            const choice = without.ready ? 'Можно ответить' : without.action === 'skip' ? 'Пропустить' : 'Подождать';
            const target = without.event_id === snapshot.analysis.focus_event_id ? 'Цель та же.' :
              without.focus ? 'Новая цель · ' + without.focus : 'Цель исчезла.';
            output.textContent = choice + ' · ' + fmt(snapshot.score) + ' → ' + fmt(without.score) + '. ' + target;
          } catch (e) { output.textContent = e.message; test.disabled = false; }
        });
      }
    }
    const target = item || events.get(snapshot.analysis.focus_event_id);
    $('review-box').hidden = !snapshot.observation_channel || !snapshot.snapshot_id;
    $('positive').disabled = !target?.in_window;
    $('review-target').textContent = target ? who(target) + ' · ' + target.text : 'Выбери реплику в ленте.';
  }
  function interpret(a) {
    const d = a.interpretation, card = $('interpretation');
    card.replaceChildren();
    card.hidden = !d?.kind;
    $('policy').hidden = !d?.scores;
    if (card.hidden) return;
    node(card,'strong',describe(d));
    if (d.grounding === 'missing') node(card,'p',d.kind === 'time' ? 'Время не найдено' : 'Количество не найдено','missing');
    for (const id of d.support_ids || []) {
      const r = events.get(id);
      if (r) button(card,'Деталь · ' + r.text,'link',() => choose(id));
    }
    node(card,'p',tones[d.tone] ? (d.scope === 'thread' ? 'Тон ветки' : 'Тон окна') + ' · ' + tones[d.tone] +
      ' · сигналов ' + d.count : 'Явных признаков настроения нет','small');
    if (!d.scores) return;
    const box = $('action-scores');
    box.replaceChildren();
    node(box,'p',(d.learned ? 'Правила и обученные веса' : 'Правила') + ' · Баллы действий считаются отдельно от порога ответа.','small');
    for (const [name,value] of Object.entries(d.scores).sort((a,b) => b[1]-a[1])) {
      const row = node(box,'div',null,name === a.action ? 'good' : '');
      node(row,'span',actions[name] || name);
      node(row,'span',fmt(value),'num');
    }
    node(box,'p',(actions[a.action] || a.action) + ' · ' + a.action_reason,'small');
  }
  function explain() {
    const a = snapshot.analysis, p = a.reply_score || {};
    const blocked = ['wait','skip'].includes(a.action);
    const auto = ['active','dry_run'].includes(snapshot.mode);
    const ready = auto ? snapshot.action === 'respond' : p.ready && !blocked;
    $('stamp').textContent = clock(snapshot.checked_at) + ' UTC';
    $('verdict').textContent = ready ? 'Можно ответить' : (auto ? snapshot.action : a.action) === 'skip' ? 'Пропустить' : 'Подождать';
    $('verdict').className = ready ? 'good' : 'wait';
    $('reason').textContent = auto ? snapshot.reason : blocked ? a.action_reason :
      !p.ready ? 'До порога не хватает ' + fmt(Math.max(0,p.threshold - p.score)) + ' балла.' : a.action_reason;
    $('focus-quote').textContent = a.focus || 'Подходящей реплики пока нет.';
    interpret(a);
    $('value').textContent = fmt(p.score);
    $('goal').textContent = 'Порог ' + fmt(p.threshold);
    const span = Math.max(p.threshold * 1.24, p.score * 1.06, 1);
    $('fill').style.width = (100 * Math.max(p.score,0) / span) + '%';
    $('decision-card').classList.toggle('reached',Boolean(p.ready));
    $('arc').setAttribute('stroke-dasharray', (82 * Math.min(1,Math.max(0,p.score / p.threshold || 0))) + ' 100');
    const subtotal = source => parts.reduce((sum,part) => sum + (events.get(part.event_id)?.source === source ? part.value : 0),0);
    $('voice-score').textContent = fmt(subtotal('speech'));
    $('chat-score').textContent = fmt(subtotal('chat'));
    $('sum-score').textContent = fmt(p.score);
    $('mark').style.left = (100 * p.threshold / span) + '%';
    $('parts').replaceChildren();
    for (const part of parts) {
      const row = events.get(part.event_id);
      const b = button($('parts'),null,'part',() => choose(part.event_id));
      b.disabled = !row;
      node(b,'span',names[part.kind] || part.kind);
      node(b,'span','+' + fmt(part.value),'num');
      const share = p.score > 0 ? part.value / p.score : 0;
      b.style.setProperty('--share', (100 * share) + '%');
      b.title = 'Доля в оценке · ' + share.toLocaleString('ru-RU',{style:'percent',maximumFractionDigits:1});
      if (row) node(b,'span',who(row) + ' · ' + row.text,'snippet');
    }
    if (!parts.length) node($('parts'),'p',a.reason || 'Баллы за этот момент не начислены.');
    const before = snapshot.previous_score;
    $('changes').textContent = !before ? '' : before.same_cause ?
      'Тот же повод · ' + fmt(before.score) + ' → ' + fmt(p.score) : 'Смена повода · прошлый балл ' + fmt(before.score);
    for (const change of before?.changes || []) {
      const part = change.after || change.before;
      const delta = (change.after?.value || 0) - (change.before?.value || 0);
      const line = node($('changes'),'div',(delta > 0 ? '+' : '') + fmt(delta) + ' · ' + (names[part.kind] || part.kind),
        delta > 0 ? 'good' : 'wait');
      if (change.previous_event) node(line,'span',' · ' + change.previous_event.text);
    }
    const box = $('ranking');
    box.replaceChildren();
    node(box,'p',a.reason || 'Выбор не зафиксирован.');
    function candidates(parent, rows) {
      for (const r of rows || []) {
        const event = events.get(r.event_id);
        if (!event) continue;
        const line = node(parent,'div',null,'candidate');
        const b = button(line,who(event) + ' · ' + event.text,'line',() => choose(r.event_id));
        if (r.event_id === a.focus_event_id) b.classList.add('wait');
        node(line,'div',['Ранг ' + fmt(r.score),r.direct && 'обращение',r.question && 'вопрос',r.repeated && 'общая реакция',
          r.echo && 'повтор',r.uncertain_speech && 'неясный голос',r.cross_source > 0 && 'связь с другим источником ' + fmt(r.cross_source),
          Number.isFinite(r.freshness) && 'свежесть ' + Math.round(100*r.freshness) + '%'].filter(Boolean).join(' · '),'candidate-info');
      }
    }
    let ranking = snapshot.focus_ranking || [];
    const history = [];
    while (ranking[0]?.replaced && Array.isArray(ranking[0].replaced.candidates) && history.length < 3) {
      const prior = ranking[0].replaced;
      history.unshift(prior);
      ranking = prior.candidates;
    }
    for (const step of history) {
      const old = node(box,'details');
      old.open = true;
      node(old,'summary','До смены цели');
      candidates(old,step.candidates);
      node(box,'div',step.reason,'changed');
    }
    candidates(box,snapshot.focus_ranking);
    for (const id of snapshot.focus_ranking?.[0]?.unsupported || []) {
      const event = events.get(id);
      if (event) {
        node(box,'p','Смена цели отменена. Для этого вопроса нет дополнительной опоры.','changed');
        button(box,who(event) + ' · ' + event.text,'line',() => choose(id));
      }
    }
    if (ranking.length) node(box,'p','Ранг определяет порядок кандидатов. Порог ответа проверяется отдельно.','small');
    const outcome = $('outcome');
    outcome.replaceChildren();
    const plan = snapshot.llm_input?.window_analysis?.reaction_plan || a.guidance;
    node(outcome,'p',[actions[a.action],plan].filter(Boolean).join(' · '));
    if (snapshot.generation_reason) node(outcome,'p',snapshot.generation_reason);
    if (snapshot.llm_input) node(outcome,'p','Фрагментов в запросе · ' + (snapshot.llm_event_ids?.length || 0));
    if (snapshot.delivery) node(outcome,'p','Доставка · ' + ({awaiting_confirmation:'ожидает подтверждения',rejected:'отклонено'}[snapshot.delivery] || snapshot.delivery));
    if (!snapshot.delivery && !snapshot.llm_input && !snapshot.generation_reason) {
      node(outcome,'p',fixed() ? 'Нет сведений о генерации и доставке.' : 'Черновик можно проверить под лентой. Отправка в Twitch отключена.','small');
    }
  }
  function comparison() {
    const box = $('experiments');
    box.replaceChildren();
    $('range-box').hidden = !data.compare;
    $('report').replaceChildren();
    $('scan').disabled = false;
    if (!data.compare) {
      $('summary').textContent = 'Для пересчёта выбери запись или эфир из списка источников.';
      return;
    }
    const base = data.compare[0];
    for (const v of data.compare) {
      const row = node(box,'div',null,'variant');
      node(row,'strong',v.label);
      const cell = node(row,'div',v.focus || 'Нет цели','text');
      if (base.event_id !== v.event_id) node(cell,'div','Смена цели','changed');
      node(row,'span',fmt(v.score) + ' / ' + fmt(v.threshold),'num');
      node(row,'strong',v.ready ? 'Можно ответить' : v.action === 'skip' ? 'Пропустить' : 'Подождать',v.ready ? 'good' : 'wait');
    }
    const changed = data.compare.slice(1).filter(v => v.event_id !== base.event_id).length;
    $('summary').textContent = 'Смена цели в ' + changed + ' из ' + (data.compare.length-1) + ' вариантов. Для оценки качества нужна ручная разметка.';
  }
  async function scan() {
    const revision = version, report = $('report');
    $('scan').disabled = true;
    report.textContent = 'Считаю решения по каждому событию…';
    try {
      const result = await api('/studio/window',{source,cursor:position,login:$('login').value.trim(),scan:true});
      if (version !== revision) return;
      report.replaceChildren();
      node(report,'p','События ' + result.first + '–' + result.last + '. Цель или готовность изменились в ' + result.changes.length + ' окнах.');
      for (const at of result.changes) button(report,'Сравнить №' + at,'outline',() => move(at));
      for (const row of result.rows) {
        node(report,'h3',row.label + ' · разных поводов ' + row.causes.length + ' · срабатываний ' + row.total);
        for (const cause of row.causes) {
          button(report,'№' + cause.cursor + ' · ' + cause.focus + '  ×' + cause.count,'outline',() => {
            $('speech').checked = true;
            $('threshold').value = 'balanced';
            $('supported').checked = row.supported;
            picked = thread = null;
            filter = 'all';
            position = cause.cursor;
            setView('air');
            $('sources').scrollIntoView();
          });
        }
      }
    } catch (e) { if (version === revision) { report.replaceChildren(); warning(e); } }
    finally { if (version === revision) $('scan').disabled = false; }
  }
  async function evaluate() {
    const box = $('metrics'), dataset = $('dataset');
    $('evaluate').disabled = dataset.disabled = true;
    box.textContent = 'Пересчитываю проверенные окна…';
    try {
      const result = await api('/studio/evaluate',{source:dataset.value});
      box.replaceChildren();
      if (result.count) {
        node(box,'p','Окон ' + result.count + ' · ожидался ответ в ' + result.positives + ' · порог 1,00');
        for (const row of result.rows) {
          const line = node(box,'div',null,'metrics-row');
          node(line,'strong',row.label);
          node(line,'span','Попаданий ' + row.true_triggers,'good');
          node(line,'span','Лишних ' + row.false_triggers,'wait');
          node(line,'span','Пропусков ' + row.missed_triggers);
        }
        node(box,'p','Ответ на другую реплику считается и лишним срабатыванием, и пропуском нужной цели. Правило разработано на пилоте. Проверяй его отдельно на новых эфирах.','small');
      } else node(box,'p','Нет подходящих оценок. Открой запись в «Эфире», выбери реплику и оцени момент.');
      if (result.skipped) node(box,'p','Пропущено окон без исходной записи или с несколькими оценками · ' + result.skipped,'small');
    } catch (e) { box.textContent = e.message; }
    finally { $('evaluate').disabled = dataset.disabled = false; }
  }
  function buttons() {
    $('pause').hidden = !(live() || source.startsWith('profile:')) || view === 'compare';
    $('pause').textContent = paused ? 'Продолжить' : 'Пауза';
    $('playback').hidden = fixed();
    const count = data?.count || 0;
    $('seek').max = Math.max(1,count);
    $('seek').value = position || 1;
    updateSeek();
    $('seek').disabled = count < 2;
    $('position').textContent = (position || 0) + ' / ' + count;
    $('prev').disabled = !position || position <= 1;
    $('next').disabled = $('last').disabled = !position || position >= count;
    $('source-status').textContent = live() ? (paused ? 'Просмотр на паузе · сбор продолжается' : status(channel())) :
      'Локальный повтор · без отправки';
    for (const k of ['threshold','speech','supported']) $(k).disabled = view === 'compare';
    renderReply();
  }
  function showEmpty(message) {
    $('air').hidden = $('compare').hidden = true;
    $('empty').hidden = false;
    $('empty').textContent = message;
  }
  function settings() {
    return {source, timing:$('threshold').value, speech:$('speech').checked,
      supported:$('supported').checked, login:$('login').value.trim()};
  }

  const profile = $('draft-profile'), autoReply = $('auto-reply');
  let reply = null, loadingProfiles = false, composerReady = false;
  const attempted = new Set();
  function resetComposer() {
    reply = null;
    attempted.clear();
    composerReady = autoReply.checked = false;
    profile.value = '';
    $('composer').hidden = true;
    $('reply-notice').textContent = '';
    $('reply-box').hidden = true;
    $('reply-text').textContent = $('reply-target').textContent = '';
  }
  function renderReply() {
    const active = Boolean(data?.reply_id && snapshot?.analysis && !fixed());
    $('composer').hidden = !active;
    if (!active) return;
    const locked = Boolean(reply && reply.stage !== 'approved');
    profile.disabled = locked;
    $('load-profiles').disabled = loadingProfiles;
    $('auto-option').hidden = !live();
    autoReply.disabled = !profile.value || (!autoReply.checked && (paused || locked));
    $('reply').disabled = !composerReady || loadingProfiles || !snapshot.analysis.focus;
    $('reply').hidden = locked;
    $('reply-hint').textContent = autoReply.checked
      ? 'Автоответ · ' + (paused ? 'пауза' : 'пока открыт эфир') + '. Новые черновики расходуют API OpenAI. Без отправки в Twitch.'
      : 'OpenAI получит выбранные сообщения и речь. Расход API профиля · без отправки в Twitch.';
    $('reply-box').hidden = !reply;
    if (!reply) return;
    const {stage, text} = reply;
    const pending = stage === 'pending', caution = stage === 'warn';
    $('reply-box').classList.toggle('caution',caution);
    $('reply-title').textContent = caution ? reply.warning : pending ? 'Готовлю черновик…' :
      stage === 'approved' ? 'Одобрено · без отправки' : (reply.automatic ? 'Автоответ' : 'Черновик') + ' · вариант ' + reply.variant;
    $('reply-stamp').textContent = reply.stamp;
    $('reply-target').textContent = reply.target;
    const message = caution ? 'Ответ может оказаться неуместным или содержать догадку. Создать черновик за счёт API?' :
      text || 'Разбираю выбранный момент…';
    if ($('reply-text').textContent !== message) $('reply-text').textContent = message;
    $('reply-continue').hidden = !caution;
    $('reply-again').hidden = $('reply-approve').hidden = stage !== 'review';
    $('reply-dismiss').hidden = pending;
    $('reply-dismiss').textContent = caution ? 'Отмена' : stage === 'review' ? 'Отклонить' : 'Закрыть';
  }
  async function loadProfiles() {
    if (loadingProfiles) return;
    const selected = source;
    loadingProfiles = true;
    $('reply-notice').textContent = 'Загружаю профили…';
    renderReply();
    try {
      const users = await api('/studio/profiles');
      if (source !== selected) return;
      if (!users.length) throw Error('Нет профилей с ключом OpenAI и настройками парса.');
      profile.replaceChildren(new Option('Выбрать профиль OpenAI',''),...users.map(u => new Option(u.name,u.id)));
      profile.value = '';
      profile.hidden = false;
      $('load-profiles').hidden = true;
      $('reply-notice').textContent = '';
      profile.focus();
    } catch (e) { if (selected === source) $('reply-notice').textContent = e.message; }
    finally { loadingProfiles = false; renderReply(); }
  }
  async function generate(confirmed = false) {
    const current = reply;
    if (!current || current.stage === 'pending') return;
    current.stage = 'pending';
    $('reply-notice').textContent = '';
    renderReply();
    try {
      const result = await api('/studio/draft',{source,profile:profile.value,reply_id:current.key,
        auto:current.automatic && !current.variant,confirmed});
      if (reply !== current) return;
      Object.assign(current,{stage:'review',key:result.reply_id,text:result.text,variant:current.variant+1});
      if (!result.openai) $('reply-notice').textContent = 'Реакция собрана локально без расхода API.';
    } catch (e) {
      if (reply !== current) return;
      if (current.variant) current.stage = 'review';
      else reply = null;
      autoReply.checked = false;
      $('reply-notice').textContent = e.message + (current.variant ? ' Предыдущий вариант сохранён.' : '');
    }
    renderReply();
  }
  function offerReply(automatic) {
    if (!composerReady || !data?.reply_id || !snapshot?.analysis?.focus || fixed() ||
        (reply && (automatic || reply.stage !== 'approved'))) return;
    if (!profile.value) {
      if (automatic) return;
      if (profile.hidden) void loadProfiles();
      else { profile.focus(); $('reply-notice').textContent = 'Сначала выбери профиль для генерации.'; }
      return;
    }
    const a = snapshot.analysis, score = a.reply_score;
    const ready = score.ready && !['wait','skip'].includes(a.action);
    if (automatic && (!autoReply.checked || !live() || paused || view !== 'air' || document.hidden ||
        !ready || !score.cause_id || data.attempted || attempted.has(score.cause_id))) return;
    $('reply-notice').textContent = '';
    reply = {key:data.reply_id, target:a.focus, automatic, variant:0, cause:score.cause_id,
      stage:ready ? 'new' : 'warn', stamp:'#' + snapshot.channel + ' · №' + position + ' · ' + clock(snapshot.checked_at) + ' UTC',
      warning:!score.ready ? 'Порог не достигнут · ' + fmt(score.score) + ' из ' + fmt(score.threshold) :
        'Бот предлагает ' + (a.action === 'skip' ? 'пропустить' : 'подождать')};
    if (ready) { attempted.add(reply.cause); void generate(); }
    else { renderReply(); $('reply-dismiss').focus(); }
  }
  $('load-profiles').onclick = loadProfiles;
  $('reply').onclick = () => offerReply(false);
  $('reply-continue').onclick = () => { attempted.add(reply.cause); void generate(true); };
  $('reply-again').onclick = () => void generate();
  $('reply-dismiss').onclick = () => {
    reply = null;
    $('reply-notice').textContent = '';
    renderReply();
    $('reply').focus();
  };
  $('reply-approve').onclick = () => {
    reply.stage = 'approved';
    $('reply-notice').textContent = 'Текст остался в этой вкладке. Закрой карточку, чтобы продолжить.';
    renderReply();
    $('reply-dismiss').focus();
  };
  profile.onchange = () => {
    reply = null;
    autoReply.checked = false;
    $('reply-notice').textContent = '';
    renderReply();
  };
  autoReply.onchange = () => { renderReply(); offerReply(true); };
  async function refresh() {
    const revision = ++version;
    if (!['air','compare'].includes(view)) return;
    $('kind').textContent = live() ? 'НАБЛЮДЕНИЕ · #' + source.slice(5) : fixed() ? 'СНИМОК РЕШЕНИЯ' :
      source === 'demo' ? 'ПРИМЕР · ФИНАЛ' : 'ЗАПИСЬ · #' + source.split('-')[0];
    $('page-title').textContent = view === 'air' ? 'Разбор автоответа' : 'Сравнение вариантов';
    if (!data) showEmpty('Получаю события…');
    buttons();
    try {
      let next;
      if (source.startsWith('profile:')) {
        const liveTraces = await api('/lab/live');
        const id = source.slice(8);
        next = {snapshot:liveTraces.find(r => (r.owner_profile_id || r.profile_id) === id && r.delivery === 'awaiting_confirmation') ||
          liveTraces.find(r => r.profile_id === id)};
      } else {
        next = await api('/studio/window',{...settings(), cursor: live() && !paused ? null : position, compare:view === 'compare'});
      }
      if (revision !== version || !['air','compare'].includes(view)) return;
      warning();
      const changed = !data || position !== next.snapshot?.replay_cursor || JSON.stringify(data) !== JSON.stringify(next);
      data = next;
      snapshot = data.snapshot;
      position = snapshot?.replay_cursor || null;
      composerReady = true;
      buttons();
      offerReply(true);
      if (!snapshot?.analysis) {
        showEmpty('Ждём первое событие. ' + (live() ? status(channel()) : 'Проверь, включено ли наблюдение.'));
        return;
      }
      $('empty').hidden = true;
      $('air').hidden = view !== 'air';
      $('compare').hidden = view !== 'compare';
      if (view === 'compare') { comparison(); return; }
      if (!changed) return;
      events = new Map(snapshot.event_rows.map(r => [r.id,r]));
      parts = snapshot.analysis.reply_score?.parts || [];
      if (!events.has(picked)) picked = null;
      explain(); feed(!paused || !picked); details();
    } catch (e) {
      if (revision === version) { warning(e); showEmpty('Не удалось получить решение. Проверь источник и подключение.'); }
    }
  }
  function move(n) {
    composerReady = false;
    renderReply();
    position = n;
    picked = thread = null;
    $('review-result').textContent = '';
    if (live()) paused = true;
    void refresh();
  }
  async function rate(verdict) {
    const focus = verdict === 'reply' ? picked || snapshot.analysis.focus_event_id : '';
    const id = snapshot.snapshot_id;
    try {
      await api('/lab/reviews',{snapshot_id:id,subject:'',recording_session:source,queue:'closed',verdict,focus_label:focus});
      if (snapshot?.snapshot_id === id) $('review-result').textContent = 'Оценка сохранена в разметке.';
      $('metrics').replaceChildren();
      if ($('bench').hasAttribute('src')) $('bench').contentWindow.postMessage({reviewsChanged:true},location.origin);
    } catch (e) { warning(e); }
  }
  async function poll() {
    if (polling || changing || document.hidden) return;
    polling = true;
    try {
      const next = await api('/studio/channels');
      if (changing) return;
      const shape = s => JSON.stringify([s.channels.map(c => [c.name,c.access,c.running,c.voice_mode]),s.archives,s.speakers_available]);
      const changed = shape(next) !== shape(state);
      state = next;
      if (changed) {
        updateSources();
        if (view === 'channels') showRoster();
        if ((live() && !channel()?.running) || (!fixed() && !live() && source !== 'demo' && !state.archives.includes(source))) {
          const stopped = live() && channel()?.stream === 'offline';
          const name = source.slice(5);
          select(state.archives.find(id => id.startsWith(name+'-')) || 'demo');
          if (stopped) $('ended').textContent = 'Эфир #' + name + ' недоступен. Наблюдение остановлено.';
          return;
        }
      }
      for (const el of document.querySelectorAll('[data-status]')) {
        const c = state.channels.find(c => c.name === el.dataset.status);
        if (c) el.textContent = status(c);
      }
      if (view === 'air' && (live() || source.startsWith('profile:')) && !paused) await refresh();
    } catch (e) { warning(e); }
    finally { polling = false; }
  }
  if ($('profiles').querySelector('main')) {
    document.querySelector('[data-tab=profiles]').hidden = false;
    $('safety').textContent = 'В профилях доступна отправка';
  }
  window.showLiveProfile = id => select('profile:' + id);
  window.addEventListener('message',ev => {
    if (ev.origin === location.origin && ev.source === $('bench').contentWindow && /^[a-f0-9]{64}$/.test(ev.data?.decision))
      select('snapshot:' + ev.data.decision);
  });
  for (const tab of document.querySelectorAll('[data-tab]')) tab.onclick = () => setView(tab.dataset.tab);
  for (const b of document.querySelectorAll('[data-filter]')) b.onclick = () => {
    if (b.dataset.filter === 'all') $('speaker-filter').value = '';
    filter = b.dataset.filter; thread = null; feed(true);
  };
  $('speaker-filter').onchange = () => {
    if (live() && $('speaker-filter').value) { version++; paused = true; }
    picked = thread = null;
    filter = 'all';
    buttons(); feed(true); details();
  };
  $('unthread').onclick = () => {thread = null; feed(true);};
  $('dismiss').onclick = () => {picked = null; feed(false); details();};
  $('manage').onclick = () => setView('channels');
  $('back-air').onclick = () => setView('air');
  $('scan').onclick = scan;
  $('evaluate').onclick = evaluate;
  $('dataset').onchange = () => $('metrics').replaceChildren();
  $('source').onchange = e => select(e.target.value,null,view);
  function updateSeek() {
    const seek = $('seek');
    const progress = seek.max > 1 ? (seek.value - 1) / (seek.max - 1) : 0;
    seek.style.setProperty('--progress', (100 * progress) + '%');
  }
  $('seek').oninput = () => {
    updateSeek();
    $('position').textContent = $('seek').value + ' / ' + data.count;
  };
  $('seek').onchange = () => move(Number($('seek').value));
  $('prev').onclick = () => move(position-1);
  $('next').onclick = () => move(position+1);
  $('last').onclick = () => move(data.count);
  $('pause').onclick = () => {
    paused = !paused;
    version++;
    if (!paused) { picked = thread = null; $('speaker-filter').value = ''; void refresh(); }
    buttons();
  };
  $('positive').onclick = () => rate('reply');
  $('negative').onclick = () => rate('no_reply');
  for (const id of ['threshold','speech','supported','login']) $(id).onchange = () => {
    composerReady = autoReply.checked = false;
    renderReply();
    picked = thread = null; $('review-result').textContent = ''; void refresh();
  };
  $('feed').addEventListener('scroll', () => {
    const list = $('feed');
    if (view === 'air' && live() && !paused && list.scrollTop + list.clientHeight < list.scrollHeight - 40) {
      paused = true;
      version++;
      buttons();
    }
  });
  permissionOptions($('access'),'watch');
  $('add-channel').onsubmit = e => {
    e.preventDefault();
    const name = $('channel-name').value.trim().replace(/^#/,'').toLowerCase();
    if (state.channels.some(c => c.name === name)) return warning(Error('Этот канал уже в списке. Доступ можно изменить в его строке.'));
    void change({action:'access',channel:name,access:$('access').value});
  };
  async function init() {
    try {
      state = await api('/studio/channels');
      const active = state.channels.find(c => c.running);
      select(active ? 'live:' + active.name : state.archives[0] || 'demo');
    } catch (e) { warning(e); }
    setInterval(poll,2300);
  }
  void init();
})();
