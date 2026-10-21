function toggleTheme() {
  var root = document.documentElement;
  var dark = root.dataset.theme ? root.dataset.theme === 'dark'
    : window.matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
  try { localStorage.setItem('stereoid-theme', root.dataset.theme); } catch (e) {}
}

(function () {
  // Function search
  var input = document.getElementById('search');
  var list = document.getElementById('search-results');
  var index = window.STEREOID_INDEX || [];
  var root = input ? input.dataset.root : '';
  var sel = -1;
  function esc(s) { return s.replace(/[&<>"]/g, function (c) { return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]; }); }
  function render(q) {
    q = q.trim().toLowerCase();
    sel = -1;
    if (!q) { list.hidden = true; list.innerHTML = ''; return; }
    var hits = index.filter(function (e) {
      return e.n.toLowerCase().indexOf(q) >= 0 || e.m.toLowerCase().indexOf(q) >= 0;
    }).sort(function (a, b) {
      return (a.n.toLowerCase().indexOf(q) === 0 ? 0 : 1) - (b.n.toLowerCase().indexOf(q) === 0 ? 0 : 1);
    }).slice(0, 30);
    list.innerHTML = hits.length ? hits.map(function (e) {
      return '<li><a href="' + root + e.p + '"><code>' + esc(e.n) + '</code><span class="m">' + esc(e.m) + '</span></a></li>';
    }).join('') : '<li><a>No matches</a></li>';
    list.hidden = false;
  }
  if (input) {
    input.addEventListener('input', function () { render(input.value); });
    input.addEventListener('keydown', function (ev) {
      var links = list.querySelectorAll('a[href]');
      if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp') {
        ev.preventDefault();
        sel = Math.max(0, Math.min(links.length - 1, sel + (ev.key === 'ArrowDown' ? 1 : -1)));
        links.forEach(function (l, i) { l.classList.toggle('sel', i === sel); });
      } else if (ev.key === 'Enter' && links.length) {
        window.location.href = links[Math.max(sel, 0)].getAttribute('href');
      } else if (ev.key === 'Escape') {
        list.hidden = true;
      }
    });
    document.addEventListener('click', function (ev) {
      if (!ev.target.closest('.search')) list.hidden = true;
    });
    document.addEventListener('keydown', function (ev) {
      if (ev.key === '/' && document.activeElement !== input) { ev.preventDefault(); input.focus(); }
    });
  }

  // Workflow filter on the API index
  var buttons = document.querySelectorAll('.filter button');
  buttons.forEach(function (btn) {
    btn.addEventListener('click', function () {
      var f = btn.dataset.filter;
      buttons.forEach(function (b) { b.classList.toggle('on', b === btn); });
      document.querySelectorAll('.api-table tr[data-wf]').forEach(function (tr) {
        tr.classList.toggle('hidden', f !== 'all' && tr.dataset.wf.split(' ').indexOf(f) < 0);
      });
      document.querySelectorAll('.module').forEach(function (m) {
        m.classList.toggle('hidden', !m.querySelector('tr[data-wf]:not(.hidden)'));
      });
    });
  });
})();
