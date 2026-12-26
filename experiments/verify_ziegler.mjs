// Independent check with the pinned upstream browser rules. No policy code is called.
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const folder = path.resolve(process.argv[2] ?? 'results/ziegler-ranked');
const lock = JSON.parse(fs.readFileSync(path.join(root, 'benchmarks/ziegler-lock.json'), 'utf8'));
// The original numeric text preserves all 64 bits of upstream seeds.
const parseRecord = text => JSON.parse(text,(key,value,context) =>
  typeof value==='number' && Number.isInteger(value) && !Number.isSafeInteger(value)
    ? BigInt(context.source) : value);
const summary = parseRecord(fs.readFileSync(path.join(folder, 'summary.json'), 'utf8'));
const hash = data => createHash('sha256').update(data).digest('hex');
const source = fs.readFileSync(path.join(root, 'build/reference', lock.commit, 'web/static/game.js'));
if (lock.commit !== summary.reference.commit || hash(source) !== lock.sha256['web/static/game.js']) {
  throw new Error('reference revision mismatch');
}
const { Game } = await import('data:text/javascript;base64,' + source.toString('base64'));
const rows = fs.readFileSync(path.join(folder,'deals.jsonl'),'utf8').trim().split(/\r?\n/).map(parseRecord);
const groups = new Map();
const card = n => [0,1,3,2][Math.floor(n/13)]*13+n%13;
let count = 0;
for (const r of rows) {
  const key = r.suits + '/' + r.arm;
  if (!groups.has(key)) groups.set(key,new Map());
  const seedKey=String(r.seed);
  if (groups.get(key).has(seedKey)) throw new Error('duplicate deal');
  const game = new Game(r.suits, BigInt(r.seed));
  const deck = [r.suits,...game.columns.flatMap(c=>c.map(card)),...game.stock.slice().reverse().map(card)];
  if (deck.length!==105 || hash(Buffer.from(deck))!==r.deck_sha256) throw new Error('different starting deck');
  for (const [from,start,to] of r.trace) {
    const m = from===-1 ? {deal:true} : {from,to,count:game.columns[from].length-start};
    const error=game.check(m);
    if (error) throw new Error(`illegal ${key} / ${r.seed} / ${JSON.stringify(m)}: ${error}`);
    game.applyRaw(m);
    count++;
  }
  if (game.isWon()!==r.won || game.completed.length!==r.sets || r.trace.length!==r.steps) {
    throw new Error(`incorrect outcome at ${key} / ${r.seed}`);
  }
  groups.get(key).set(seedKey,r.won);
}
for (const g of summary.groups) {
  const group=groups.get(g.suits+'/'+g.arm);
  const [,first,n]=summary.schedule.find(([s])=>s===g.suits);
  if (!group || group.size!==n || n!==g.games) throw new Error('incomplete schedule');
  let wins=0;
  for (let i=0;i<n;i++) {
    const seedKey=String(BigInt(first)+BigInt(i));
    if (!group.has(seedKey)) throw new Error('missing seed');
    wins+=Number(group.get(seedKey));
  }
  if (wins!==g.wins) throw new Error('win total mismatch');
}
if (groups.size!==summary.groups.length) throw new Error('unexpected arm');
const result={commit:lock.commit,verified_deals:rows.length,verified_atomic_actions:count,
              all_openings_and_outcomes_match:true,trace_file_sha256:hash(fs.readFileSync(path.join(folder,'deals.jsonl')))};
fs.writeFileSync(path.join(folder,'independent-replay.json'),JSON.stringify(result,null,2)+'\n');
console.log(JSON.stringify(result));
