// k6 load profile: ramp to 1000 QPS against GET /search.
//
//   k6 run -e TOKEN_WHALE=... -e TOKEN_SMALL=... bench/search.js
//
// The traffic model is the part that matters. Two things are deliberately NOT uniform:
//
// 1. **Query popularity is Zipfian.** Real search traffic has a heavy head — a small number of
//    queries account for a large share of volume. That is the entire premise of the result cache
//    (HLD §5), so a benchmark that fired uniformly-random queries would produce a ~0% hit rate
//    and measure a system nobody is running. `zipfQuery()` reproduces the head.
//
// 2. **Tenant traffic is skewed.** The whale issues most of the queries, matching the corpus
//    distribution in seed.py. Splitting the p95 by tenant is what exposes the noisy-neighbour
//    effect: if a small tenant's p95 tracks the whale's, they are contending for the same shards.
//
// `http_req_duration` is reported per-tenant via tags, so the summary answers "did the whale hurt
// the long tail?" rather than just "what was the average".

import http from 'k6/http';
import { check } from 'k6';
import { Trend, Rate } from 'k6/metrics';

const API = __ENV.API_URL || 'http://localhost:8000';
const TOKEN_WHALE = __ENV.TOKEN_WHALE;
const TOKEN_SMALL = __ENV.TOKEN_SMALL;

// Per-tenant latency, so the whale's numbers cannot hide the long tail's.
const whaleLatency = new Trend('latency_whale', true);
const smallLatency = new Trend('latency_small', true);
const cacheHits = new Rate('cache_hit_rate');
const degraded = new Rate('degraded_rate');

const COMMON = 'revenue report quarterly annual summary growth strategy plan review update'.split(' ');
const MID = (
  'kubernetes postgres latency throughput migration incident postmortem deployment cluster ' +
  'shard replica index pipeline budget forecast compliance audit vendor'
).split(' ');

// CACHE_BUST=1 appends a unique nonce to every query, so every request is a cache MISS.
//
// This exists because the cached run is *too* flattering to be the only number reported. With a
// realistic Zipfian head and a 60s TTL, the result cache absorbs almost all of the traffic and
// the reported p95 becomes the p95 of a Redis GET — a true number that answers the wrong
// question. Running both is the honest thing: the cached number is what production feels like,
// the uncached number is what the engine can actually sustain when the cache cannot save it.
const CACHE_BUST = __ENV.CACHE_BUST === '1';

export const options = {
  scenarios: {
    ramp_to_1000_qps: {
      executor: 'ramping-arrival-rate',
      // Arrival-rate, NOT ramping-vus. A VU-based test measures how fast the system *lets* you
      // go; an arrival-rate test holds the offered load at 1000 QPS whether the system keeps up
      // or not, which is the only way a latency number under load means anything.
      startRate: 50,
      timeUnit: '1s',
      preAllocatedVUs: 100,
      maxVUs: 800,
      stages: [
        { target: 200, duration: '20s' },   // warm caches
        { target: 600, duration: '20s' },
        { target: 1000, duration: '30s' },  // the target
        { target: 1000, duration: '60s' },  // hold — this is the window that counts
        { target: 0, duration: '10s' },
      ],
    },
  },
  thresholds: {
    // The assignment's target. A failing threshold fails the run — the number is not decorative.
    'http_req_duration{expected_response:true}': ['p(95)<500'],
    'http_req_failed': ['rate<0.01'],
  },
};

// A realistically sized query pool. POOL=190 (the raw term cross-product) is far too small: at
// 1000 QPS every distinct query is cached within the first second and the hit rate pins at ~99%,
// which measures Redis rather than the service. Real search traffic has a heavy head AND a long
// tail of near-unique queries, so we build a pool of QUERY_POOL distinct queries and sample it
// Zipfian. The head repeats (and caches); the tail mostly does not.
const QUERY_POOL = Number(__ENV.QUERY_POOL || 5000);

const POOL = (() => {
  const out = [];
  for (let i = 0; i < QUERY_POOL; i++) {
    const a = COMMON[i % COMMON.length];
    const b = MID[(i * 7) % MID.length];
    // The index suffix is what makes the tail genuinely distinct rather than a re-roll of the
    // same handful of term pairs.
    out.push(i < 20 ? `${a} ${b}` : `${a} ${b} ${i}`);
  }
  return out;
})();

// Zipf-ish: rank 1 is sampled far more often than rank N. Squaring the uniform biases hard
// toward the head, which is the shape that makes a result cache worth having at all.
function zipfIndex(n) {
  const r = Math.random();
  return Math.min(n - 1, Math.floor(n * r * r));
}

function zipfQuery() {
  return POOL[zipfIndex(POOL.length)];
}

export default function () {
  // 70/30 whale/small, mirroring the corpus skew.
  const isWhale = Math.random() < 0.7;
  const token = isWhale ? TOKEN_WHALE : TOKEN_SMALL;

  let q = zipfQuery();
  if (CACHE_BUST) {
    q += ` ${__VU}x${__ITER}`;  // unique per request => guaranteed cache miss
  }

  const res = http.get(
    `${API}/search?q=${encodeURIComponent(q)}&size=10`,
    {
      headers: { Authorization: `Bearer ${token}` },
      tags: { tenant: isWhale ? 'whale' : 'small' },
    },
  );

  (isWhale ? whaleLatency : smallLatency).add(res.timings.duration);
  cacheHits.add(res.headers['X-Cache'] === 'HIT');
  degraded.add(res.headers['X-Degraded'] !== undefined);

  check(res, {
    'status is 200': (r) => r.status === 200,
    'has hits array': (r) => {
      try { return Array.isArray(r.json().hits); } catch { return false; }
    },
  });
}
