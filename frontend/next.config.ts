import type {NextConfig} from "next";
// A Vercel production build fixes the API address into the bundle, and the edge proxy in
// vercel.json needs its two variables at request time (an unset one is sent literally). Refuse to
// build a deployment that would call localhost or fail the API's edge check. Values are never printed.
if(process.env.VERCEL_ENV==="production"){
 const env=process.env,missing=["NEXT_PUBLIC_API_URL","VISIONIQ_API_ORIGIN","VISIONIQ_EDGE_SECRET"].filter(n=>!env[n]);
 if(missing.length) throw new Error(`Set ${missing.join(", ")} for Production in the Vercel project (docs/cloud-deployment.md), then redeploy.`);
 if(/localhost|127\.0\.0\.1/.test(env.NEXT_PUBLIC_API_URL!)) throw new Error("NEXT_PUBLIC_API_URL must not point at localhost in a production deployment.");
 const secret=env.VISIONIQ_EDGE_SECRET!;
 if(secret.length<32||secret.trim()!==secret) throw new Error("VISIONIQ_EDGE_SECRET must equal the API's edge secret exactly: at least 32 characters, no spaces or line breaks.");
}
const config:NextConfig={
 output:"standalone",
 async headers(){
  return [{source:"/:path*",headers:[
    {key:"Referrer-Policy",value:"no-referrer"},
    {key:"X-Content-Type-Options",value:"nosniff"},
    {key:"Content-Security-Policy",value:"frame-ancestors 'none'; object-src 'none'; base-uri 'self'"},
    {key:"Permissions-Policy",value:"camera=(self), microphone=(), geolocation=()"}
  ]}]
 }
};
export default config;
