// Keep synthetic signups and mailbox queries on a known loopback test stack.
// WEB_PORT, API_PORT and MAIL_PORT match the Compose variables of the stack under test.
const offset = process.env.VIQ_ARCHIVE === "1" ? 30 : process.env.VIQ_RELEASE === "1" ? 20 : process.env.VIQ_CLEAN === "1" ? 10 : 0;
const port = (name: string, base: number) => process.env[name] || String(base + offset);
export const web = "http://localhost:" + port("WEB_PORT", 13759);
export const api = "http://localhost:" + port("API_PORT", 18759) + "/api/v1";
export const mail = "http://localhost:" + port("MAIL_PORT", 18059) + "/api/v1";
