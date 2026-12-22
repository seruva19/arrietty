import { readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";

const root = path.resolve(import.meta.dirname, "..");
const lock = JSON.parse(await readFile(path.join(root, "package-lock.json"), "utf8"));
const packages = Object.entries(lock.packages)
  .filter(([location, metadata]) => location.startsWith("node_modules/") && !metadata.dev)
  .sort((left, right) => left[0].localeCompare(right[0]));

const sections = [];
for (const [location, metadata] of packages) {
  const packageDir = path.join(root, location);
  const packageJson = JSON.parse(await readFile(path.join(packageDir, "package.json"), "utf8"));
  const licenseFiles = (await readdir(packageDir))
    .filter((name) => /^(license|licence|copying)(\..*)?$/i.test(name))
    .sort();
  if (!licenseFiles.length) {
    throw new Error(`No license file found for ${packageJson.name}@${packageJson.version}`);
  }
  const texts = [];
  for (const licenseFile of licenseFiles) {
    texts.push((await readFile(path.join(packageDir, licenseFile), "utf8")).trim());
  }
  sections.push([
    `${packageJson.name}@${packageJson.version}`,
    `Declared license: ${packageJson.license || metadata.license || "see text below"}`,
    "",
    ...texts,
  ].join("\n"));
}

const divider = "-".repeat(79);
const output = [
  "Arrietty frontend third-party licenses",
  "",
  "This file accompanies the compiled web assets distributed with Arrietty.",
  "It is generated from the production dependency tree in package-lock.json.",
  "",
  divider,
  sections.join(`\n\n${divider}\n`),
  "",
].join("\n");
const target = path.join(root, "frontend", "public", "THIRD_PARTY_LICENSES.txt");

if (process.argv.includes("--check")) {
  const current = await readFile(target, "utf8").catch(() => "");
  if (current !== output) {
    throw new Error("Frontend license bundle is stale; run npm run licenses:frontend");
  }
  console.log(`Frontend license bundle is current (${packages.length} packages).`);
} else {
  await writeFile(target, output, "utf8");
  console.log(`Wrote ${path.relative(root, target)} (${packages.length} packages).`);
}
