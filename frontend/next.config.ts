import type {NextConfig} from "next";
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
