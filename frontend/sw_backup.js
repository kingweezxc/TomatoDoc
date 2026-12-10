/* TomatoDoc service worker: keeps the app, the AI models and TensorFlow.js
   on the phone so leaves can be checked with no signal.

   - The page and /models/config.json: network first (so a new app version
     or a new detector is noticed right away when online), saved copy when
     offline.
   - Model files, TensorFlow.js, icons: saved copy first. Each detector
     version lives in its own folder (/models/<version>/...), so a new
     version is always downloaded fresh and the old one stays usable
     offline until the user installs the update.
   - /api/*: always the network (the page keeps its own offline copy of the
     advice and FPA list). */
const VERSION = 'tomatodoc-v4';
const SHELL = ['/', '/manifest.webmanifest', '/icons/pwa-192x192.png'];

async function cacheLatestDetector(cache) {
  const res = await fetch('/models/config.json', { cache: 'no-store' });
  if (!res.ok) throw new Error('Missing /models/config.json');
  const cfg = await res.clone().json();
  await cache.put('/models/config.json', res);
  for (const dir of [cfg.disease_path, cfg.gate_path]) {
    const modelRes = await fetch(dir + 'model.json');
    if (!modelRes.ok) throw new Error('Missing ' + dir + 'model.json');
    const json = await modelRes.clone().json();
    await cache.put(dir + 'model.json', modelRes);
    const files = (json.weightsManifest || []).flatMap(group => group.paths || []);
    await cache.addAll(files.map(file => dir + file));
  }
}

self.addEventListener('install', event => {
  event.waitUntil((async () => {
    const cache = await caches.open(VERSION);
    await cache.addAll(SHELL);
    // Offline diagnosis files are saved when available; the app still
    // installs and works online if they are missing.
    try {
      await cache.add('/vendor/tf.min.js');
      await cacheLatestDetector(cache);
    } catch (error) {
      console.warn('TomatoDoc: offline diagnosis files not saved yet:', error);
    }
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    // Move saved model files from older caches into the new one, so an app
    // update does not throw away the detector a farmer already downloaded.
    const current = await caches.open(VERSION);
    for (const name of await caches.keys()) {
      if (name === VERSION) continue;
      const old = await caches.open(name);
      for (const req of await old.keys()) {
        const path = new URL(req.url).pathname;
        if (path.startsWith('/models/') || path.startsWith('/vendor/')) {
          if (!(await current.match(req))) {
            const res = await old.match(req);
            if (res) await current.put(req, res);
          }
        }
      }
      await caches.delete(name);
    }
    await self.clients.claim();
  })());
});

async function networkFirst(request, cacheKey) {
  try {
    const fresh = await fetch(request, { cache: 'no-store' });
    if (fresh.ok) {
      const cache = await caches.open(VERSION);
      cache.put(cacheKey, fresh.clone());
    }
    return fresh;
  } catch {
    return (await caches.match(cacheKey)) || Response.error();
  }
}

self.addEventListener('fetch', event => {
  const request = event.request;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname.startsWith('/api/')) return;            // always live

  const isPage = request.mode === 'navigate' || url.pathname === '/' || url.pathname.endsWith('.html');
  if (isPage) { event.respondWith(networkFirst(request, '/')); return; }
  if (url.pathname === '/models/config.json') { event.respondWith(networkFirst(request, '/models/config.json')); return; }

  // Model files, tf.min.js, icons, manifest: saved copy first.
  event.respondWith((async () => {
    const saved = await caches.match(request);
    if (saved) return saved;
    const fresh = await fetch(request);
    if (fresh.ok) {
      const cache = await caches.open(VERSION);
      cache.put(request, fresh.clone());
    }
    return fresh;
  })());
});