import Image from "next/image";
// Unoptimized preserves the browser session cookie on private and blob URLs.
export default function PrivateImage({ src, alt }: {
  src: string;
  alt: string;
}) {
  return <Image unoptimized loading="eager" width={960} height={720} src={src} alt={alt} />;
}
