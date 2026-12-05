import fs from 'node:fs';
import path from 'node:path';
import { KynException } from './values.mjs';

export function resolveRealPath(targetPath) {
  const resolved = path.resolve(String(targetPath));
  if (fs.existsSync(resolved)) {
    return fs.realpathSync(resolved);
  }
  const missing = [];
  let cur = resolved;
  while (!fs.existsSync(cur)) {
    const parent = path.dirname(cur);
    if (parent === cur) break;
    missing.unshift(path.basename(cur));
    cur = parent;
  }
  const baseReal = fs.existsSync(cur) ? fs.realpathSync(cur) : cur;
  return missing.length ? path.join(baseReal, ...missing) : baseReal;
}

export function isPathWithin(targetReal, rootReal) {
  if (targetReal === rootReal) return true;
  const rootPrefix = rootReal.endsWith(path.sep) ? rootReal : rootReal + path.sep;
  return targetReal.startsWith(rootPrefix);
}

function normalizePathList(list) {
  if (!Array.isArray(list)) return [];
  return list
    .filter((item) => typeof item === 'string' && item.trim().length > 0)
    .map((item) => resolveRealPath(item));
}

function normalizeStringList(list) {
  if (!Array.isArray(list)) return [];
  return list
    .filter((item) => typeof item === 'string' && item.trim().length > 0)
    .map((item) => item.trim());
}

export function normalizePolicy(policy = null, sandbox = false) {
  if (!policy && !sandbox) return null;
  const raw = policy && typeof policy === 'object' ? policy : {};
  const netRaw = raw.net ?? raw.web ?? {};
  const fsRaw = raw.fs ?? {};
  const pyRaw = raw.pyBridge ?? raw.py_bridge ?? {};
  const limitsRaw = raw.limits ?? {};

  const normalized = {
    restricted: Boolean(sandbox || policy),
    fs: {
      read: normalizePathList(fsRaw.read),
      write: normalizePathList(fsRaw.write),
    },
    net: {
      allowDomains: normalizeStringList(netRaw.allowDomains).map((d) => d.toLowerCase()),
      maxRequests: Number.isSafeInteger(netRaw.maxRequests) && netRaw.maxRequests >= 0
        ? netRaw.maxRequests
        : (netRaw.allowDomains?.length ? 32 : 0),
      timeoutMs: Number.isSafeInteger(netRaw.timeoutMs) && netRaw.timeoutMs > 0
        ? netRaw.timeoutMs
        : 5000,
    },
    pyBridge: {
      allowModules: normalizeStringList(pyRaw.allowModules),
    },
    limits: {
      maxSteps: Number.isSafeInteger(limitsRaw.maxSteps) && limitsRaw.maxSteps > 0 ? limitsRaw.maxSteps : null,
      maxFrames: Number.isSafeInteger(limitsRaw.maxFrames) && limitsRaw.maxFrames > 0 ? limitsRaw.maxFrames : null,
      maxMemoryBytes: Number.isSafeInteger(limitsRaw.maxMemoryBytes) && limitsRaw.maxMemoryBytes > 0 ? limitsRaw.maxMemoryBytes : null,
      maxWallTimeMs: Number.isFinite(limitsRaw.maxWallTimeMs) && limitsRaw.maxWallTimeMs > 0 ? limitsRaw.maxWallTimeMs : null,
    },
    wasmOffload: Boolean(raw.wasmOffload),
    trace: Boolean(raw.trace),
    traceLimit: Number.isSafeInteger(raw.traceLimit) && raw.traceLimit > 0 ? raw.traceLimit : null,
  };
  return normalized;
}

function isPrivateIpv4Octets(a, b) {
  if (a === 0) return true; // 0.0.0.0/8
  if (a === 127) return true; // 127.0.0.0/8 loopback
  if (a === 10) return true; // 10.0.0.0/8 RFC1918
  if (a === 172 && b >= 16 && b <= 31) return true; // 172.16.0.0/12 RFC1918
  if (a === 192 && b === 168) return true; // 192.168.0.0/16 RFC1918
  if (a === 169 && b === 254) return true; // 169.254.0.0/16 link-local / cloud metadata
  if (a === 100 && b >= 64 && b <= 127) return true; // 100.64.0.0/10 CGNAT
  return false;
}

function parseIpv4IntPart(part) {
  if (/^0x[0-9a-f]+$/i.test(part)) return Number.parseInt(part, 16);
  if (/^0[0-7]+$/.test(part)) return Number.parseInt(part, 8);
  if (/^\d+$/.test(part)) return Number.parseInt(part, 10);
  return Number.NaN;
}

function parseFlexibleIpv4(host) {
  const parts = host.split('.');
  if (parts.length === 1) {
    const n = parseIpv4IntPart(parts[0]);
    if (!Number.isFinite(n) || n < 0 || n > 0xffffffff) return null;
    return [(n >>> 24) & 0xff, (n >>> 16) & 0xff, (n >>> 8) & 0xff, n & 0xff];
  }
  if (parts.length === 4) {
    const octets = parts.map(parseIpv4IntPart);
    if (octets.every((v) => Number.isFinite(v) && v >= 0 && v <= 255)) return octets;
  }
  if (parts.length === 2) {
    const a = parseIpv4IntPart(parts[0]);
    const b = parseIpv4IntPart(parts[1]);
    if (Number.isFinite(a) && a >= 0 && a <= 255 && Number.isFinite(b) && b >= 0 && b <= 0xffffff) {
      return [a, (b >>> 16) & 0xff, (b >>> 8) & 0xff, b & 0xff];
    }
  }
  if (parts.length === 3) {
    const a = parseIpv4IntPart(parts[0]);
    const b = parseIpv4IntPart(parts[1]);
    const c = parseIpv4IntPart(parts[2]);
    if (Number.isFinite(a) && a >= 0 && a <= 255 && Number.isFinite(b) && b >= 0 && b <= 255 && Number.isFinite(c) && c >= 0 && c <= 0xffff) {
      return [a, b, (c >>> 8) & 0xff, c & 0xff];
    }
  }
  return null;
}

export function isPrivateOrLoopbackHost(hostname) {
  const h = String(hostname ?? '').replace(/^\[|\]$/g, '').split('%')[0].replace(/\.+$/, '').toLowerCase();
  if (!h) return true;
  if (h === 'localhost' || h.endsWith('.localhost')) return true;
  if (h === '::1' || h === '::' || h === '0:0:0:0:0:0:0:1' || h === '0:0:0:0:0:0:0:0') return true;

  const ipv4Octets = parseFlexibleIpv4(h);
  if (ipv4Octets) {
    return isPrivateIpv4Octets(ipv4Octets[0], ipv4Octets[1]);
  }

  // IPv6 ULA (fc00::/7), link-local (fe80::/10), and IPv4-mapped (::ffff:...)
  if (h.includes(':')) {
    if (/^(fc|fd)[0-9a-f]{2}:/i.test(h) || /^fe[89ab][0-9a-f]:/i.test(h) || /^ff[0-9a-f]{2}:/i.test(h)) return true;
    const compatDot = /^::(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/i.exec(h);
    if (compatDot) {
      return isPrivateIpv4Octets(Number(compatDot[1]), Number(compatDot[2]));
    }
    const mappedHex = /^(?:::ffff:|0:0:0:0:0:ffff:)([0-9a-f]{1,4}):([0-9a-f]{1,4})$/i.exec(h);
    if (mappedHex) {
      const hi = parseInt(mappedHex[1], 16);
      const lo = parseInt(mappedHex[2], 16);
      return isPrivateIpv4Octets((hi >> 8) & 0xff, hi & 0xff);
    }
    const mappedDot = /^(?:::ffff:|0:0:0:0:0:ffff:)(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/i.exec(h);
    if (mappedDot) {
      return isPrivateIpv4Octets(Number(mappedDot[1]), Number(mappedDot[2]));
    }
  }

  return false;
}

export function extractHostname(urlOrHost) {
  const raw = String(urlOrHost ?? '').trim();
  if (!raw) throw new KynException('ValueError', 'URL hoặc tên miền không được rỗng.');
  const hasScheme = /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(raw);
  let parsed;
  try {
    parsed = new URL(hasScheme ? raw : `https://${raw}`);
  } catch {
    throw new KynException('ValueError', `URL không hợp lệ: ${raw}`);
  }
  if (hasScheme && parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new KynException(
      'PermissionError',
      `PermissionError (--sandbox): Giao thức '${parsed.protocol}' bị từ chối bởi sandbox policy (chỉ hỗ trợ http: và https:).`,
    );
  }
  return parsed.hostname.replace(/^\[|\]$/g, '').toLowerCase();
}

export function domainMatches(hostname, pattern) {
  const h = String(hostname ?? '').replace(/^\[|\]$/g, '').replace(/\.$/, '').toLowerCase();
  const p = String(pattern ?? '').replace(/^\[|\]$/g, '').replace(/\.$/, '').toLowerCase();
  if (p === '*') {
    return !isPrivateOrLoopbackHost(h);
  }
  if (p.startsWith('*.')) {
    const suffix = p.slice(2);
    if (isPrivateOrLoopbackHost(h) && !isPrivateOrLoopbackHost(suffix)) return false;
    return h === suffix || h.endsWith('.' + suffix);
  }
  return h === p;
}

export function assertFsAllowed(policy, targetPath, mode = 'read') {
  if (!policy) return;
  const allowList = mode === 'write' ? policy.fs.write : policy.fs.read;
  if (!allowList.length) {
    throw new KynException('PermissionError', `PermissionError (--sandbox): Quyền fs.${mode} bị từ chối bởi sandbox policy cho '${targetPath}'.`);
  }
  const realTarget = resolveRealPath(targetPath);
  for (const root of allowList) {
    if (isPathWithin(realTarget, root)) return realTarget;
  }
  throw new KynException('PermissionError', `PermissionError (--sandbox): Đường dẫn '${targetPath}' nằm ngoài phạm vi fs.${mode} cho phép.`);
}

export function assertNetAllowed(policy, urlOrHost, currentRequests = 0) {
  if (!policy) return;
  const allowDomains = policy.net.allowDomains;
  if (!allowDomains.length) {
    throw new KynException('PermissionError', `PermissionError (--sandbox): Truy cập mạng tới '${urlOrHost}' bị từ chối bởi sandbox policy.`);
  }
  if (currentRequests >= policy.net.maxRequests) {
    throw new KynException('PermissionError', `PermissionError (--sandbox): Vượt quá giới hạn số lượt request mạng (${policy.net.maxRequests}).`);
  }
  const hostname = extractHostname(urlOrHost);
  if (!allowDomains.some((pat) => domainMatches(hostname, pat))) {
    throw new KynException('PermissionError', `PermissionError (--sandbox): Tên miền '${hostname}' không nằm trong net.allowDomains của sandbox policy.`);
  }
}

export function assertPyBridgeAllowed(policy, modName) {
  if (!policy) return;
  const allowModules = policy.pyBridge.allowModules;
  if (!allowModules.length) {
    throw new KynException('PermissionError', `PermissionError (--sandbox): py_bridge bị vô hiệu hóa bởi sandbox policy.`);
  }
  const rootMod = String(modName).split('.')[0];
  if (!allowModules.includes(modName) && !allowModules.includes(rootMod)) {
    throw new KynException('PermissionError', `PermissionError (--sandbox): Module '${modName}' không nằm trong pyBridge.allowModules của sandbox policy.`);
  }
}

export function createPolicyChecker(policy) {
  if (!policy) return null;
  return {
    policy,
    checkFs: (targetPath, mode = 'read') => assertFsAllowed(policy, targetPath, mode),
    checkNet: (urlOrHost, currentRequests = 0) => assertNetAllowed(policy, urlOrHost, currentRequests),
    checkPyBridge: (modName) => assertPyBridgeAllowed(policy, modName),
  };
}
