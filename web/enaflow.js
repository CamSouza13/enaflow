/* enaflow.js: flow-based Ecological Network Analysis in the browser.
 * A port of the Python package. flow[i][j] is the flow from compartment i to j.
 */
(function (root) {
  "use strict";

  function zeros(n, m) { var a = []; for (var i = 0; i < n; i++) { a.push(new Array(m).fill(0)); } return a; }
  function sum(v) { var s = 0; for (var i = 0; i < v.length; i++) s += v[i]; return s; }

  function inverse(A) {
    var n = A.length, M = A.map(function (r, i) { var e = new Array(n).fill(0); e[i] = 1; return r.concat(e); });
    for (var c = 0; c < n; c++) {
      var p = c;
      for (var r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      if (Math.abs(M[p][c]) < 1e-14) throw new Error("matrix is singular");
      var t = M[c]; M[c] = M[p]; M[p] = t;
      var d = M[c][c];
      for (var j = 0; j < 2 * n; j++) M[c][j] /= d;
      for (var r2 = 0; r2 < n; r2++) if (r2 !== c) {
        var f = M[r2][c];
        if (f !== 0) for (var j2 = 0; j2 < 2 * n; j2++) M[r2][j2] -= f * M[c][j2];
      }
    }
    return M.map(function (r) { return r.slice(n); });
  }

  function makeModel(m) {
    var n = m.names.length;
    if (!n) throw new Error("a model needs at least one compartment");
    function vec(v, label) {
      if (v === undefined || v === null) return new Array(n).fill(0);
      if (v.length !== n) throw new Error(label + " must have length " + n);
      v.forEach(function (x) { if (!(isFinite(x) && x >= 0)) throw new Error(label + " must be finite and non-negative"); });
      return v.slice();
    }
    if (m.flow.length !== n) throw new Error("flow must have " + n + " rows");
    m.flow.forEach(function (r) {
      if (r.length !== n) throw new Error("flow must have " + n + " columns in every row");
      r.forEach(function (x) { if (!(isFinite(x) && x >= 0)) throw new Error("flow must be finite and non-negative"); });
    });
    var out = { names: m.names.slice(), n: n, flow: m.flow.map(function (r) { return r.slice(); }),
                input: vec(m.input, "input"), export: vec(m.export, "export"), respiration: vec(m.respiration, "respiration"),
                storage: m.storage ? vec(m.storage, "storage") : null };
    out.output = out.export.map(function (e, i) { return e + out.respiration[i]; });
    out.tin = out.input.map(function (z, j) { var s = z; for (var i = 0; i < n; i++) s += out.flow[i][j]; return s; });
    out.tout = out.output.map(function (y, i) { return y + sum(out.flow[i]); });
    out.imbalance = out.tin.map(function (a, i) {
      var b = out.tout[i], d = Math.abs(a - b);
      return b > 0 ? 100 * d / b : (d > 0 ? Infinity : 0);
    });
    return out;
  }

  function cv(M) {
    var flat = [].concat.apply([], M), n = flat.length, mean = sum(flat) / n, ss = 0;
    for (var i = 0; i < n; i++) ss += (flat[i] - mean) * (flat[i] - mean);
    return Math.sqrt(ss / (n - 1)) / mean;
  }

  function flowAnalysis(model, tolPercent) {
    var m = makeModel(model), n = m.n, i, j;
    if (tolPercent === undefined) tolPercent = 5;
    if (tolPercent !== null) {
      var worst = 0; for (i = 1; i < n; i++) if (m.imbalance[i] > m.imbalance[worst]) worst = i;
      if (!(m.imbalance[worst] < tolPercent)) {
        throw new Error("model is not at steady state within " + tolPercent + "% (worst compartment: " + m.names[worst] + ")");
      }
    }
    var T = m.tin, G = zeros(n, n), GP = zeros(n, n), IG = zeros(n, n), IGP = zeros(n, n);
    for (i = 0; i < n; i++) for (j = 0; j < n; j++) {
      G[i][j] = T[i] !== 0 ? m.flow[i][j] / T[i] : 0;
      GP[i][j] = T[j] !== 0 ? m.flow[i][j] / T[j] : 0;
      IG[i][j] = (i === j ? 1 : 0) - G[i][j];
      IGP[i][j] = (i === j ? 1 : 0) - GP[i][j];
    }
    var N = inverse(IG), NP = inverse(IGP), z = m.input;
    var boundary = sum(z), tst = sum(T), internal = 0;
    for (i = 0; i < n; i++) internal += sum(m.flow[i]);
    var tstp = internal + boundary + sum(m.output);
    var fciNum = 0, direct = 0, indirect = 0, mode1 = 0, mode2 = 0, sG = 0, sGP = 0, sIndO = 0, sIndI = 0, ampO = 0, ampI = 0;
    for (i = 0; i < n; i++) fciNum += (N[i][i] - 1) / N[i][i] * T[i];
    for (i = 0; i < n; i++) for (j = 0; j < n; j++) {
      var id = i === j ? 1 : 0;
      direct += z[i] * G[i][j];
      indirect += z[i] * (N[i][j] - id - G[i][j]);
      mode1 += z[i] * N[i][j] / N[j][j];
      mode2 += z[i] * N[i][j] * (N[j][j] - 1) / N[j][j];
      sG += G[i][j]; sGP += GP[i][j];
      sIndO += N[i][j] - id - G[i][j]; sIndI += NP[i][j] - id - GP[i][j];
      if (i !== j) {
        if (Math.round(N[i][j] * 1e10) / 1e10 > 1) ampO++;
        if (Math.round(NP[i][j] * 1e10) / 1e10 > 1) ampI++;
      }
    }
    mode1 -= boundary;
    var stats = {
      "Boundary": boundary, "TST": tst, "TSTp": tstp, "APL": tst / boundary, "FCI": fciNum / tst,
      "BFI": boundary / tst, "DFI": direct / tst, "IFI": indirect / tst, "ID.F": indirect / direct,
      "ID.F.I": sIndI / sGP, "ID.F.O": sIndO / sG, "HMG.I": cv(GP) / cv(NP), "HMG.O": cv(G) / cv(N),
      "AMP.I": ampI, "AMP.O": ampO, "mode0.F": boundary, "mode1.F": mode1, "mode2.F": mode2,
      "mode3.F": mode1, "mode4.F": boundary
    };
    return { names: m.names, T: T, G: G, GP: GP, N: N, NP: NP, stats: stats };
  }

  function ascendency(model) {
    var m = makeModel(model), n = m.n, X = zeros(n + 3, n + 3), i, j;
    for (i = 0; i < n; i++) {
      for (j = 0; j < n; j++) X[i][j] = m.flow[i][j];
      X[i][n] = m.export[i]; X[i][n + 1] = m.respiration[i]; X[n + 2][i] = m.input[i];
    }
    var tot = 0, row = new Array(n + 3).fill(0), col = new Array(n + 3).fill(0);
    for (i = 0; i < n + 3; i++) for (j = 0; j < n + 3; j++) { tot += X[i][j]; row[i] += X[i][j]; col[j] += X[i][j]; }
    if (!(tot > 0)) throw new Error("model has no flows");
    var H = 0, AMI = 0, OH = 0, parts = { input: [0, 0], internal: [0, 0], "export": [0, 0], respiration: [0, 0] };
    for (i = 0; i < n + 3; i++) for (j = 0; j < n + 3; j++) {
      var x = X[i][j]; if (x <= 0) continue;
      var p = x / tot, a = p * Math.log2(x * tot / (row[i] * col[j])), o = -x * Math.log2(x * x / (row[i] * col[j]));
      H -= p * Math.log2(p); AMI += a; OH += o;
      var key = i === n + 2 ? "input" : (j === n ? "export" : (j === n + 1 ? "respiration" : "internal"));
      parts[key][0] += a * tot; parts[key][1] += o;
    }
    var CAP = H * tot, ASC = AMI * tot, r = ASC / CAP;
    var out = { "H": H, "AMI": AMI, "Hr": H - AMI, "CAP": CAP, "ASC": ASC, "OH": OH, "ASC.CAP": r, "OH.CAP": OH / CAP,
                "robustness": r > 0 ? -r * Math.log(r) : 0, "ELD": Math.pow(2, (H - AMI) / 2), "TD": Math.pow(2, AMI) };
    Object.keys(parts).forEach(function (k) {
      out["A." + k] = parts[k][0]; out["OH." + k] = parts[k][1]; out["CAP." + k] = parts[k][0] + parts[k][1];
    });
    return out;
  }

  function structure(model) {
    var m = makeModel(model), n = m.n, A = m.flow.map(function (r) { return r.map(function (x) { return x > 0 ? 1 : 0; }); });
    var L = 0, i, j; for (i = 0; i < n; i++) L += sum(A[i]);
    // Strongly connected components (Tarjan).
    var index = 0, stack = [], on = new Array(n).fill(false), idx = new Array(n).fill(-1), low = new Array(n).fill(0), sizes = [];
    function visit(v) {
      idx[v] = low[v] = index++; stack.push(v); on[v] = true;
      for (var w = 0; w < n; w++) if (A[v][w]) {
        if (idx[w] < 0) { visit(w); low[v] = Math.min(low[v], low[w]); }
        else if (on[w]) low[v] = Math.min(low[v], idx[w]);
      }
      if (low[v] === idx[v]) { var size = 0, u; do { u = stack.pop(); on[u] = false; size++; } while (u !== v); sizes.push(size); }
    }
    for (i = 0; i < n; i++) if (idx[i] < 0) visit(i);
    var big = sizes.filter(function (s) { return s > 1; });
    // Spectral radius by power iteration on A + I, which removes periodicity.
    // Early ratios can agree by coincidence, so convergence requires ten
    // consecutive stable steps.
    var v = new Array(n).fill(1), lam = 0, stable = 0;
    for (var it = 0; it < 20000; it++) {
      var w2 = new Array(n).fill(0), norm = 0;
      for (i = 0; i < n; i++) { var s = v[i]; for (j = 0; j < n; j++) s += A[i][j] * v[j]; w2[i] = s; norm += s; }
      var next = norm / sum(v);
      for (i = 0; i < n; i++) w2[i] /= norm;
      v = w2;
      stable = Math.abs(next - lam) < 1e-13 * Math.max(1, next) ? stable + 1 : 0;
      lam = next;
      if (stable >= 10) break;
    }
    var lam1 = lam - 1;
    return { "n": n, "L": L, "C": L / (n * n), "LD": L / n, "lam1A": lam1, "d": Math.abs(lam1 - L / n),
             "no.scc": sizes.length, "no.scc.big": big.length, "pscc": sum(big) / n };
  }

  function residenceTime(model) {
    var m = makeModel(model);
    if (!m.storage) throw new Error("model has no storage values");
    return m.storage.map(function (x, i) { return m.tin[i] > 0 ? x / m.tin[i] : Infinity; });
  }

  var api = { makeModel: makeModel, flowAnalysis: flowAnalysis, ascendency: ascendency, structure: structure,
              residenceTime: residenceTime, inverse: inverse };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Enaflow = api;
})(typeof self !== "undefined" ? self : this);
