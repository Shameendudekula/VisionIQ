ARG NODE_IMAGE=node:24-alpine@sha256:deb5d6677935319519001805859a80efb24b45a7e9e291f574809f3b938eba6f
FROM ${NODE_IMAGE} AS deps
WORKDIR /app
COPY package*.json ./
RUN npm ci --no-fund --no-audit
FROM ${NODE_IMAGE} AS build
WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY . .
ARG NEXT_PUBLIC_API_URL
ARG NEXT_PUBLIC_MAILPIT_PORT
# Optional (cloud only): the API's own wss:// address when the web host proxies HTTP but not
# WebSockets. Empty keeps the local behaviour (WebSockets go to NEXT_PUBLIC_API_URL).
ARG NEXT_PUBLIC_WS_URL
# Optional (cloud only): "websocket" carries every live-camera mode over one WebSocket session,
# and an API base URL sends uploads straight to the API with a single-use ticket. Empty keeps the
# local behaviour (per-frame HTTP; uploads through NEXT_PUBLIC_API_URL).
ARG NEXT_PUBLIC_LIVE_TRANSPORT
ARG NEXT_PUBLIC_DIRECT_UPLOAD_URL
ENV NEXT_TELEMETRY_DISABLED=1
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL
RUN npm run build
FROM ${NODE_IMAGE} AS runner
WORKDIR /app
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1
COPY --from=build /app/.next/standalone ./
COPY --from=build /app/.next/static ./.next/static
COPY --from=build /app/public ./public
RUN mkdir -p .next/cache && chown node:node .next/cache
USER node
EXPOSE 3000
CMD ["node","server.js"]
