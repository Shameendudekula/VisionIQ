// VisionIQ: student-credit scale-to-zero deployment (docs/cloud-deployment.md).
//
// Deploy into an empty resource group in a subscription whose spending limit is ON:
//   az deployment group create -g <rg> -f deploy/azure/main.bicep -p @<your params file>
// Secrets are parameters marked @secure(): pass them at deployment time, never commit them.
//
// Cost guards built in (do not change without re-running docs/cloud-cost.py):
// - Consumption workload profile only: no Dedicated profile, private endpoint or planned
//   maintenance window (those add the hourly environment management charge).
// - Every app and job scales to zero; nothing has minReplicas > 0 (idle charges apply only then).
// - Log Analytics has a hard daily ingestion cap below the monthly free allowance.
// - Azure Files Standard LRS, transaction optimised, small quotas. No container registry: public
//   GHCR images, which contain no model weights.

targetScope = 'resourceGroup'

@description('Azure region. The deployment runs in Austria East (resource group visioniq).')
param location string = 'austriaeast'

@description('Short lowercase prefix for resource names.')
@maxLength(12)
param prefix string = 'visioniq'

// Legacy parameter files containing backendImage/mlImage cannot supply this release.
@description('Reviewed non-root AMD64 backend SHA-256, without prefix.')
@minLength(64)
@maxLength(64)
param backendDigest string

@description('Reviewed non-root AMD64 ML SHA-256, without prefix.')
@minLength(64)
@maxLength(64)
param mlDigest string

@description('The web app origin on Vercel, e.g. https://visioniq.vercel.app (no trailing slash).')
param webOrigin string

@description('Upstash Redis host name (for the KEDA wake scaler; TLS on port 6379).')
param redisHost string

@description('SMTP user: the dedicated VisionIQ Gmail address.')
param smtpUsername string

@description('From header, e.g. "VisionIQ <address>"; the address must be smtpUsername.')
param emailFrom string

@description('Cron (UTC) for the periodic sweep job: outbox relay, notifier and maintenance once.')
param sweepCron string = '7 */3 * * *'

@description('Log Analytics daily ingestion cap in GB (30 x cap must stay under the 5 GB free tier).')
param logDailyCapGb string = '0.15'

@description('vCPU of the ML runtime (Consumption pairs: 1.0/2Gi, 1.5/3Gi, 2.0/4Gi).')
param mlCpu string = '1.5'

@description('Memory of the ML runtime; must match mlCpu (2 GiB per vCPU).')
param mlMemory string = '3Gi'

@description('Pause inference: refuse new jobs and live sessions and never start the ML runtime (docs/cloud-deployment.md#pausing-inference).')
param inferencePaused bool = true

@description('Explicit opt-in for the manual checkpoint download job. Default verifies existing artifacts offline.')
param downloadCheckpoints bool = false

@description('Owner-approved generated-regions-v1.data SHA-256 for the offline preflight.')
@minLength(64)
@maxLength(64)
param regionBankSha256 string = 'effc0250ad6f90defb80f37adf49cdf2ae3931c2d15c4f6d9c7f2a2264b1eb3b'

@description('Deployment safeguards (docs/cloud-deployment.md#safeguards). Conservative demo defaults.')
param maxActiveJobsTotal int = 6
param monthlyJobBudget int = 3000
param liveMaxSessionSeconds int = 300
param liveMaxSessionsTotal int = 3
param liveMonthlyBudgetSeconds int = 7200
param liveUserMonthlyBudgetSeconds int = 1800
param apiRequestsPerMinute int = 300
@description('Deployment-wide account emails (registration, resend, password reset) per rolling window, as limit/seconds: keeps the sending mailbox under its daily quota.')
param mailDeploymentLimit string = '100/86400'
@description('Deployment-wide registration requests per rolling window, as limit/seconds.')
param registerDeploymentLimit string = '30/86400'
@description('Registration only with an invitation (python -m visioniq.core.security.invites). Existing accounts are unaffected.')
param registrationInviteOnly bool = true
@description('SMTP attempts (retries included) across the whole deployment per rolling window, "<limit>/<seconds>". Counted by the notifier in the database; above the email limit so retries of accepted requests still go out, below the mailbox\'s daily sending quota.')
param emailDispatchLimit string = '150/86400'
@description('Seconds the ML runtime may run per month, idle tails included: the cap on its compute cost.')
@minValue(600)
param mlMonthlyRuntimeBudgetSeconds int = 36000

@secure()
@description('postgresql+psycopg://... Neon POOLED connection string (host contains -pooler), sslmode=require.')
param databaseUrl string

@secure()
@description('postgresql+psycopg://... Neon DIRECT connection string (no -pooler), sslmode=require: LISTEN and migrations.')
param databaseDirectUrl string

@secure()
@description('rediss://default:<password>@<host>:6379/0 (Upstash, TLS).')
param redisUrl string

@secure()
@description('Upstash password alone, for the KEDA scaler.')
param redisPassword string

@secure()
@description('VISIONIQ_SECRET_KEY: at least 32 random bytes, url-safe. API only.')
param secretKey string

@secure()
@description('Shared with Vercel (VISIONIQ_EDGE_SECRET): at least 32 random characters.')
param edgeSecret string

@secure()
@description('Gmail app password of the dedicated account. Notifier only.')
param smtpPassword string

@secure()
@description('Signs registration invitations: at least 32 random characters, distinct from the other secrets. Rotating it withdraws unused invitations.')
param inviteSecret string

var backendImage = 'ghcr.io/shameendudekula/visioniq-backend@sha256:${backendDigest}'
var mlImage = 'ghcr.io/shameendudekula/visioniq-ml@sha256:${mlDigest}'
var tags = { app: 'visioniq', costProfile: 'scale-to-zero' }
var suffix = uniqueString(resourceGroup().id)

// ── Logs: capped, short retention ────────────────────────────────────────────
resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: '${prefix}-logs-${suffix}'
  location: location
  tags: tags
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
    workspaceCapping: { dailyQuotaGb: json(logDailyCapGb) }
  }
}

// ── Media and model files ────────────────────────────────────────────────────
resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: take('${prefix}${suffix}', 24)
  location: location
  tags: tags
  kind: 'StorageV2'
  sku: { name: 'Standard_LRS' }
  properties: {
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
    allowBlobPublicAccess: false
    allowSharedKeyAccess: true // Container Apps SMB mounts authenticate with the account key
    publicNetworkAccess: 'Enabled' // a private endpoint would add the environment management fee
  }
}

resource files 'Microsoft.Storage/storageAccounts/fileServices@2023-05-01' = {
  parent: storage
  name: 'default'
  properties: { shareDeleteRetentionPolicy: { enabled: true, days: 7 } }
}

resource mediaShare 'Microsoft.Storage/storageAccounts/fileServices/shares@2023-05-01' = {
  parent: files
  name: 'media'
  properties: { accessTier: 'TransactionOptimized', shareQuota: 5 }
}

resource modelShare 'Microsoft.Storage/storageAccounts/fileServices/shares@2023-05-01' = {
  parent: files
  name: 'models'
  properties: { accessTier: 'TransactionOptimized', shareQuota: 2 }
}

// ── Container Apps environment: Consumption only ─────────────────────────────
resource env 'Microsoft.App/managedEnvironments@2026-07-01' = {
  name: '${prefix}-env'
  location: location
  tags: tags
  properties: {
    environmentMode: 'WorkloadProfiles'
    zoneRedundant: false
    workloadProfiles: [{ name: 'Consumption', workloadProfileType: 'Consumption' }]
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

resource mediaStorage 'Microsoft.App/managedEnvironments/storages@2025-01-01' = {
  parent: env
  name: 'media'
  properties: {
    azureFile: {
      accountName: storage.name
      accountKey: storage.listKeys().keys[0].value
      shareName: mediaShare.name
      accessMode: 'ReadWrite'
    }
  }
}

resource modelsReadOnly 'Microsoft.App/managedEnvironments/storages@2025-01-01' = {
  parent: env
  name: 'models-ro'
  properties: {
    azureFile: {
      accountName: storage.name
      accountKey: storage.listKeys().keys[0].value
      shareName: modelShare.name
      accessMode: 'ReadOnly'
    }
  }
}

resource modelsWritable 'Microsoft.App/managedEnvironments/storages@2025-01-01' = {
  parent: env
  name: 'models-rw'
  properties: {
    azureFile: {
      accountName: storage.name
      accountKey: storage.listKeys().keys[0].value
      shareName: modelShare.name
      accessMode: 'ReadWrite'
    }
  }
}

// ── Shared settings ──────────────────────────────────────────────────────────
var dataSecrets = [
  { name: 'database-url', value: databaseUrl }
  { name: 'database-direct-url', value: databaseDirectUrl }
  { name: 'redis-url', value: redisUrl }
]
var dataEnv = [
  { name: 'VISIONIQ_ENVIRONMENT', value: 'production' }
  { name: 'VISIONIQ_DATABASE_URL', secretRef: 'database-url' }
  // LISTEN (relay, notifier) needs a session: a transaction-mode pooler never delivers NOTIFY.
  { name: 'VISIONIQ_DATABASE_LISTEN_URL', secretRef: 'database-direct-url' }
  { name: 'VISIONIQ_REDIS_URL', secretRef: 'redis-url' }
  { name: 'VISIONIQ_MEDIA_ROOT', value: '/data/media' }
  { name: 'VISIONIQ_MODEL_CACHE', value: '/models' }
  { name: 'VISIONIQ_ANALYSIS_DEADLINE_S', value: '900' }
  { name: 'VISIONIQ_LOG_FORMAT', value: 'json' }
  { name: 'VISIONIQ_ML_ON_DEMAND', value: 'true' }
  { name: 'VISIONIQ_CELERY_QUIET', value: 'true' }
  { name: 'VISIONIQ_RELAY_SWEEP_S', value: '30' }
  { name: 'VISIONIQ_NOTIFIER_POLL_S', value: '30' }
  { name: 'VISIONIQ_WORKER_REPORT_INTERVAL_S', value: '30' }
  { name: 'VISIONIQ_CHANNEL_POLL_S', value: '20' }
  { name: 'VISIONIQ_ML_IDLE_S', value: '120' }
  // Safeguards: read by the API (refusals) and by the relay and ML runtime (no wake while paused).
  { name: 'VISIONIQ_INFERENCE_PAUSED', value: string(inferencePaused) }
  { name: 'VISIONIQ_MAX_ACTIVE_JOBS_TOTAL', value: string(maxActiveJobsTotal) }
  { name: 'VISIONIQ_MONTHLY_JOB_BUDGET', value: string(monthlyJobBudget) }
  { name: 'VISIONIQ_LIVE_MAX_SESSION_S', value: string(liveMaxSessionSeconds) }
  { name: 'VISIONIQ_LIVE_MAX_SESSIONS_TOTAL', value: string(liveMaxSessionsTotal) }
  { name: 'VISIONIQ_LIVE_MONTHLY_BUDGET_S', value: string(liveMonthlyBudgetSeconds) }
  { name: 'VISIONIQ_LIVE_USER_MONTHLY_BUDGET_S', value: string(liveUserMonthlyBudgetSeconds) }
  // The ML runtime meters its own uptime; at the cap nothing wakes it until the month ends.
  { name: 'VISIONIQ_ML_MONTHLY_RUNTIME_BUDGET_S', value: string(mlMonthlyRuntimeBudgetSeconds) }
  // Every camera mode runs over the WebSocket, where the live limits apply.
  { name: 'VISIONIQ_LIVE_HTTP_ENABLED', value: 'false' }
]
var notifierEnv = [
  { name: 'VISIONIQ_PUBLIC_APP_URL', value: webOrigin }
  { name: 'VISIONIQ_EMAIL_BACKEND', value: 'smtp' }
  { name: 'VISIONIQ_EMAIL_FROM', value: emailFrom }
  { name: 'VISIONIQ_SMTP_HOST', value: 'smtp.gmail.com' }
  { name: 'VISIONIQ_SMTP_PORT', value: '465' } // implicit TLS, as scripts/setup_mailbox.py verifies
  { name: 'VISIONIQ_SMTP_SECURITY', value: 'ssl' }
  { name: 'VISIONIQ_SMTP_USERNAME', value: smtpUsername }
  { name: 'VISIONIQ_SMTP_PASSWORD', secretRef: 'smtp-password' }
  { name: 'VISIONIQ_EMAIL_DISPATCH_LIMIT', value: emailDispatchLimit }
]
var writableModelsVolume = { name: 'models', storageType: 'AzureFile', storageName: modelsWritable.name, mountOptions: 'uid=10001,gid=10001,file_mode=0600,dir_mode=0700' }
var mediaVolume = { name: 'media', storageType: 'AzureFile', storageName: mediaStorage.name, mountOptions: 'uid=10001,gid=10001,file_mode=0600,dir_mode=0700' }
var modelsVolume = { name: 'models', storageType: 'AzureFile', storageName: modelsReadOnly.name, mountOptions: 'uid=10001,gid=10001,file_mode=0400,dir_mode=0500' }

// ── API app: API + outbox relay + notifier, HTTP-scaled 0..1 ─────────────────
resource api 'Microsoft.App/containerApps@2025-01-01' = {
  name: '${prefix}-api'
  location: location
  tags: tags
  properties: {
    environmentId: env.id
    workloadProfileName: 'Consumption'
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'
        allowInsecure: false
        traffic: [{ latestRevision: true, weight: 100 }]
      }
      secrets: concat(dataSecrets, [
        { name: 'secret-key', value: secretKey }
        { name: 'edge-secret', value: edgeSecret }
        { name: 'smtp-password', value: smtpPassword }
        { name: 'invite-secret', value: inviteSecret }
      ])
    }
    template: {
      terminationGracePeriodSeconds: 60
      volumes: [mediaVolume, modelsVolume]
      containers: [
        {
          name: 'api'
          image: backendImage
          command: ['uvicorn', 'visioniq.main:create_app', '--factory', '--no-proxy-headers', '--no-access-log', '--host', '0.0.0.0', '--port', '8000']
          resources: { cpu: json('0.5'), memory: '1Gi' }
          env: concat(dataEnv, [
            { name: 'VISIONIQ_SECRET_KEY', secretRef: 'secret-key' }
            { name: 'VISIONIQ_EDGE_PROXY_SECRET', secretRef: 'edge-secret' }
            { name: 'VISIONIQ_CORS_ORIGINS', value: webOrigin }
            { name: 'VISIONIQ_PUBLIC_APP_URL', value: webOrigin }
            { name: 'VISIONIQ_API_REQUESTS_PER_MINUTE', value: string(apiRequestsPerMinute) }
            { name: 'VISIONIQ_RATE_LIMIT_MAIL_DEPLOYMENT', value: mailDeploymentLimit }
            { name: 'VISIONIQ_RATE_LIMIT_REGISTER_DEPLOYMENT', value: registerDeploymentLimit }
            { name: 'VISIONIQ_REGISTRATION_INVITE_ONLY', value: string(registrationInviteOnly) }
            { name: 'VISIONIQ_INVITE_SECRET', secretRef: 'invite-secret' }
            // Uploads (up to 64 MiB) go straight to this app with a single-use ticket.
            { name: 'VISIONIQ_DIRECT_UPLOAD_ENABLED', value: 'true' }
          ])
          volumeMounts: [
            { volumeName: 'media', mountPath: '/data/media' }
            { volumeName: 'models', mountPath: '/models' }
          ]
          probes: [
            // Liveness only: /health/ready queries PostgreSQL and Redis on every probe.
            { type: 'Startup', httpGet: { path: '/api/v1/health/live', port: 8000 }, periodSeconds: 5, failureThreshold: 24 }
            { type: 'Liveness', httpGet: { path: '/api/v1/health/live', port: 8000 }, periodSeconds: 60 }
          ]
        }
        {
          name: 'relay'
          image: backendImage
          command: ['python', '-m', 'visioniq.worker.dispatch']
          resources: { cpu: json('0.25'), memory: '0.5Gi' }
          env: dataEnv
        }
        {
          name: 'notifier'
          image: backendImage
          command: ['python', '-m', 'visioniq.worker.outbox_dispatcher']
          resources: { cpu: json('0.25'), memory: '0.5Gi' }
          // No VISIONIQ_SECRET_KEY: the notifier refuses it in production (ADR-0010).
          env: concat(dataEnv, notifierEnv)
        }
      ]
      scale: {
        minReplicas: 0
        maxReplicas: 1
        cooldownPeriod: 180
        rules: [{ name: 'http', http: { metadata: { concurrentRequests: '30' } } }]
      }
    }
  }
}

// ── ML app: consolidated runtime, started by the Redis wake list ─────────────
resource ml 'Microsoft.App/containerApps@2025-01-01' = {
  name: '${prefix}-ml'
  location: location
  tags: tags
  properties: {
    environmentId: env.id
    workloadProfileName: 'Consumption'
    configuration: {
      activeRevisionsMode: 'Single'
      secrets: concat(dataSecrets, [{ name: 'redis-password', value: redisPassword }])
    }
    template: {
      // The supervisor waits up to 540 s for a running analysis (--grace) before killing it.
      terminationGracePeriodSeconds: 600
      volumes: [mediaVolume, modelsVolume]
      containers: [
        {
          name: 'runtime'
          image: mlImage
          command: ['python', '-m', 'visioniq.worker.combined', '--grace', '540']
          resources: { cpu: json(mlCpu), memory: mlMemory }
          env: dataEnv
          volumeMounts: [
            { volumeName: 'media', mountPath: '/data/media' }
            { volumeName: 'models', mountPath: '/models' }
          ]
        }
      ]
      scale: {
        minReplicas: 0
        maxReplicas: 1
        pollingInterval: 30
        cooldownPeriod: 60
        rules: [
          {
            name: 'wake'
            custom: {
              type: 'redis'
              metadata: {
                host: redisHost
                port: '6379'
                enableTLS: 'true'
                unsafeSsl: 'false'
                databaseIndex: '0'
                listName: 'visioniq:ml-wake'
                listLength: '1'
                activationListLength: '0'
              }
              auth: [{ secretRef: 'redis-password', triggerParameter: 'password' }]
            }
          }
        ]
      }
    }
  }
}

// ── Jobs: billed only while a replica runs ───────────────────────────────────
resource sweep 'Microsoft.App/jobs@2025-01-01' = {
  name: '${prefix}-sweep'
  location: location
  tags: tags
  properties: {
    environmentId: env.id
    workloadProfileName: 'Consumption'
    configuration: {
      triggerType: 'Schedule'
      scheduleTriggerConfig: { cronExpression: sweepCron, parallelism: 1, replicaCompletionCount: 1 }
      replicaTimeout: 600
      replicaRetryLimit: 1
      secrets: concat(dataSecrets, [{ name: 'smtp-password', value: smtpPassword }])
    }
    template: {
      volumes: [mediaVolume]
      containers: [
        {
          // Re-dispatches queued jobs, then reaps stale jobs and cleans orphaned media.
          name: 'relay-maintenance'
          image: backendImage
          command: ['sh', '-c', 'python -m visioniq.worker.dispatch --once; a=$?; python -m visioniq.worker.maintenance --once; b=$?; exit $((a|b))']
          resources: { cpu: json('0.25'), memory: '0.5Gi' }
          env: dataEnv
          volumeMounts: [{ volumeName: 'media', mountPath: '/data/media' }]
        }
        {
          // Sends emails whose retry fell due while the API app was scaled to zero.
          name: 'notifier'
          image: backendImage
          command: ['python', '-m', 'visioniq.worker.outbox_dispatcher', '--once']
          resources: { cpu: json('0.25'), memory: '0.5Gi' }
          env: concat(dataEnv, notifierEnv)
        }
      ]
    }
  }
}

resource migrate 'Microsoft.App/jobs@2025-01-01' = {
  name: '${prefix}-migrate'
  location: location
  tags: tags
  properties: {
    environmentId: env.id
    workloadProfileName: 'Consumption'
    configuration: {
      triggerType: 'Manual'
      manualTriggerConfig: { parallelism: 1, replicaCompletionCount: 1 }
      replicaTimeout: 600
      replicaRetryLimit: 0
      secrets: dataSecrets
    }
    template: {
      containers: [
        {
          name: 'migrate'
          image: backendImage
          command: ['alembic', 'upgrade', 'head']
          resources: { cpu: json('0.25'), memory: '0.5Gi' }
          // Migrations run on the direct endpoint, not through the pooler.
          env: concat(
            [{ name: 'VISIONIQ_DATABASE_URL', secretRef: 'database-direct-url' }],
            filter(dataEnv, e => e.name != 'VISIONIQ_DATABASE_URL')
          )
        }
      ]
    }
  }
}

resource fetchModels 'Microsoft.App/jobs@2025-01-01' = {
  name: '${prefix}-models'
  location: location
  tags: tags
  properties: {
    environmentId: env.id
    workloadProfileName: 'Consumption'
    configuration: {
      triggerType: 'Manual'
      manualTriggerConfig: { parallelism: 1, replicaCompletionCount: 1 }
      replicaTimeout: 1800
      replicaRetryLimit: 1
    }
    template: {
      volumes: [downloadCheckpoints ? writableModelsVolume : modelsVolume]
      containers: [
        {
          name: 'models'
          image: mlImage
          command: downloadCheckpoints
            ? ['python', '-m', 'visioniq.ml.download_models']
            : ['python', '-m', 'visioniq.ml.verify_deployment', regionBankSha256]
          resources: { cpu: json('0.5'), memory: '1Gi' }
          env: [{ name: 'VISIONIQ_MODEL_CACHE', value: '/models' }]
          volumeMounts: [{ volumeName: 'models', mountPath: '/models' }]
        }
      ]
    }
  }
}

output apiOrigin string = 'https://${api.properties.configuration.ingress.fqdn}'
output storageAccount string = storage.name
