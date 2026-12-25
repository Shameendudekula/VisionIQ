export const dynamic = "force-static";

const icon = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">' +
  '<rect width="32" height="32" rx="8" fill="#153b32"/>' +
  '<g stroke="#54e2b4" stroke-width="2" fill="none" stroke-linejoin="round">' +
  '<circle cx="16" cy="16" r="11"/>' +
  '<path d="M5 16h8l6 10M10.5 6.5l5.5 9.5h11M21.5 6.5L13 21H6.5"/>' +
  '</g></svg>';

export function GET() {
  return new Response(icon, {
    headers: {"Content-Type": "image/svg+xml", "Cache-Control": "public, max-age=86400"}
  });
}
