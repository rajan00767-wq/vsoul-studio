/* Execute the UI's actual Bulk handlers without a browser or network access. */
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const html = fs.readFileSync("index.html", "utf8");
const start = html.indexOf("function cancelBulkEnhance(");
const stop = html.indexOf("function updateBulkItemUI(", start);
assert(start >= 0 && stop > start);

async function exercise(early) {
  const calls = [];
  const jobId = "c858085b-cd2e-4e60-b30d-8ae342b3b499";
  const item = { id: 1, file: new Blob(["fixture"]), status: "queued" };
  let poll;
  const noop = () => {};
  const ctx = {
    API: "/api", FormData, encodeURIComponent, console,
    bulkState: { items: [item], processing: true, cancelled: false },
    getBackdropRgb: () => "4,126,246", getResolutionFactor: () => 1,
    document: { getElementById: () => ({ style: {} }) },
    updateBulkItemUI: noop, updateBulkStats: noop, toast: noop,
    setInterval: fn => { poll = fn; return 1; }, clearInterval: noop,
    fetch: async (path, options = {}) => {
      calls.push([path, options.method || "GET"]);
      if (path === "/api/qwen/enhance") {
        assert.equal(options.body.get("priority"), "bulk");
        return { ok: true, json: async () => ({ job_id: jobId }) };
      }
      return { ok: true, json: async () => ({ status: "cancelled" }) };
    }
  };
  vm.runInNewContext(html.slice(start, stop), ctx, { timeout: 1000 });
  const pending = ctx.processBulkItem(item);
  if (early) ctx.cancelBulkEnhance();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(typeof poll, "function");
  await Promise.all([ctx.cancelBulkEnhance(), ctx.cancelBulkEnhance()]);
  await poll();
  await pending;
  assert.deepEqual(calls[0], ["/api/qwen/enhance", "POST"]);
  const count = calls.filter(([url, method]) =>
    url === "/api/jobs/" + jobId + "/cancel" && method === "POST").length;
  assert.equal(count, 1);
  assert.equal(item.status, "queued");
  assert.equal(calls.length, 2);
  return count;
}
const deadline = setTimeout(() => { throw Error("Bulk cancellation hung"); }, 5000);
exercise(true).then(() => exercise(false)).then(cancelRequests => {
  clearTimeout(deadline);
  console.log(JSON.stringify({cancelRequests}));
}).catch(err => { console.error(err); process.exitCode = 1; });
