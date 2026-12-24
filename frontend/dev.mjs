import http from "node:http";
// One always-current copy, served by FastAPI with the session WebSocket on the same origin.
const port=Number(process.env.EEG_PORT||8000);
const url="http://127.0.0.1:"+port+"/dashboard/";
http.createServer((req,res)=>{
  res.writeHead(302,{"Location":url,"Cache-Control":"no-store"});res.end();
}).listen(5173,"127.0.0.1",()=>console.log("Frontend on http://127.0.0.1:5173/ opens "+url));
