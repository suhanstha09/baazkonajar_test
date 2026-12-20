// Debug: test the port logic exactly as the module does
const val = process.env.MEDIUMTX_HLS_PORT;
console.log('env val:', val, 'type:', typeof val);

const parsed = Number(val);
console.log('parsed:', parsed, 'isFinite:', Number.isFinite(parsed));

// This is exactly what the module does
const result = Number.isFinite(parsed) ? parsed : 8888;
console.log('result (direct):', result);

// Now let's see what the module actually does
// The module code is: hlsPort: port(process.env.MEDIAMTX_HLS_PORT, 8888)
// Let me simulate the module's port function
function modulePort(value, fallback) {
    console.log('modulePort called: value=', value, 'fallback=', fallback);
    const parsed = Number(value);
    console.log('modulePort parsed:', parsed, 'isFinite:', Number.isFinite(parsed));
    const r = Number.isFinite(parsed) ? parsed : fallback;
    console.log('modulePort result:', r);
    return r;
}

const directResult = modulePort(val, 8888);
console.log('After modulePort, hlsPort should be:', directResult);
