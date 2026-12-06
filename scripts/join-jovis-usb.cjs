// Run with Node.js from the USB folder. All writes go to the selected destination.
const fs = require("node:fs");
const fsp = require("node:fs/promises");
const path = require("node:path");
const crypto = require("node:crypto");

async function main() {
  if (!process.argv[2]) throw new Error("Supply the destination directory on the PC.");
  const directory = path.resolve(process.argv[2]);
  if (!(await fsp.stat(directory)).isDirectory()) throw new Error("Destination is not a directory.");
  const manifest = JSON.parse(await fsp.readFile(path.join(__dirname, "parts.json"), "utf8"));
  const archive = "JOVIS_PROJECT_2026-11-26.zip";
  if (manifest.archive !== archive) throw new Error("Unexpected archive name.");
  const destination = path.join(directory, archive);
  const output = await fsp.open(destination, "wx");
  let finished = false;
  try {
    const hash = crypto.createHash("sha256");
    for (let i = 0; i < manifest.parts.length; i++) {
      const part = manifest.parts[i];
      const name = archive + ".part" + String(i + 1).padStart(3, "0");
      if (name !== part.name) throw new Error("Invalid part order.");
      const partHash = crypto.createHash("sha256");
      let bytes = 0;
      for await (const chunk of fs.createReadStream(path.join(__dirname, name), {highWaterMark: 1024 * 1024})) {
        hash.update(chunk); partHash.update(chunk); bytes += chunk.length;
        await output.writeFile(chunk);
      }
      if (bytes !== part.size || partHash.digest("hex") !== part.sha256) throw new Error("Part failed verification: " + name);
    }
    if (hash.digest("hex") !== manifest.sha256) throw new Error("Combined archive failed verification.");
    await output.sync();
    finished = true;
  } finally {
    await output.close();
    if (!finished) await fsp.unlink(destination);
  }
  console.log("Verified " + destination);
}
main().catch(error => { console.error(error.message); process.exitCode = 1; });
