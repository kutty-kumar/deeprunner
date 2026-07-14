-- Token bucket. KEYS[1]=bucket  ARGV={rate, capacity, now, requested}
--
-- Lua, not a Python read-modify-write, because check-and-decrement MUST be atomic. Redis runs
-- this script as a single indivisible operation. Doing it in application code means two
-- concurrent requests both GET 1 token, both decide they may proceed, and both SET 0 — the
-- limit is silently doubled under exactly the concurrency it exists to control.

local bucket   = KEYS[1]
local rate     = tonumber(ARGV[1])   -- tokens per second
local capacity = tonumber(ARGV[2])   -- burst ceiling
local now      = tonumber(ARGV[3])   -- caller's clock, seconds (float)
local wanted   = tonumber(ARGV[4])

local state  = redis.call('HMGET', bucket, 'tokens', 'ts')
local tokens = tonumber(state[1])
local last   = tonumber(state[2])

-- First sight of this bucket: start full, so a tenant's first request is never throttled.
if tokens == nil then tokens = capacity end
if last   == nil then last   = now end

-- Lazy refill: no background timer, no sweeper. Tokens accrue as a function of elapsed time,
-- computed at read. A bucket nobody touches costs nothing until it expires.
local elapsed = math.max(0, now - last)
tokens = math.min(capacity, tokens + (elapsed * rate))

if tokens < wanted then
  -- Denied. Persist the refill anyway (`tokens` grew), otherwise a client that retries in a
  -- hot loop keeps resetting its own clock and can never accumulate its way out of the limit.
  redis.call('HMSET', bucket, 'tokens', tokens, 'ts', now)
  redis.call('EXPIRE', bucket, 3600)
  -- retry_after: seconds until enough tokens have accrued. Ceil to whole seconds for the header.
  local deficit = wanted - tokens
  local retry_after = math.ceil(deficit / rate)
  return {0, tostring(tokens), retry_after}
end

tokens = tokens - wanted
redis.call('HMSET', bucket, 'tokens', tokens, 'ts', now)
redis.call('EXPIRE', bucket, 3600)
return {1, tostring(tokens), 0}
