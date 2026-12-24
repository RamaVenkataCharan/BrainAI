import {cpSync, mkdirSync} from "node:fs";
const target = new URL("./dist/", import.meta.url);
mkdirSync(target, {recursive:true});
cpSync(new URL("../backend/dashboard/",import.meta.url),target,{recursive:true,force:true});
console.log("Built frontend/dist. Use the same origin as the EEG API, or start the bundled server.");
