const val = process.env.MEDIUMTX_HLS_PORT;
console.log('MEDIUMTX_HLS_PORT =', val);
const parsed = Number(val);
console.log('Number(val) =', parsed);
console.log('Number.isFinite(parsed) =', Number.isFinite(parsed));
const result = Number.isFinite(parsed) ? parsed : 8888;
console.log('result =', result);
