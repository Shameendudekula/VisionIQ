// Subscription cost alerts at $1, $3 and $5 (docs/cloud-deployment.md, "Cost controls").
//
//   az deployment sub create -l swedencentral -f deploy/azure/budget.bicep \
//     -p contactEmail=<address> startDate=<first day of the current month>T00:00:00Z
//
// A budget only sends email. It never stops or deletes anything: it is NOT a spending cap.
// The hard stop is the Azure for Students spending limit, which must stay enabled (never
// upgrade the subscription to pay-as-you-go).

targetScope = 'subscription'

@description('Where alerts go. Passed at deployment time; never committed.')
param contactEmail string

@description('First day of the current month, e.g. 2027-01-01T00:00:00Z (Azure requires the 1st).')
param startDate string

@description('Monthly amount in the billing currency (USD for this subscription). Alerts are percentages of it.')
param amount int = 5

resource budget 'Microsoft.Consumption/budgets@2023-11-01' = {
  name: 'visioniq-monthly'
  properties: {
    category: 'Cost'
    amount: amount
    timeGrain: 'Monthly'
    timePeriod: { startDate: startDate }
    notifications: {
      actual1usd: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 20 // $1 of $5
        thresholdType: 'Actual'
        contactEmails: [contactEmail]
      }
      actual3usd: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 60 // $3 of $5
        thresholdType: 'Actual'
        contactEmails: [contactEmail]
      }
      actual5usd: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 100 // $5 of $5
        thresholdType: 'Actual'
        contactEmails: [contactEmail]
      }
      forecast5usd: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 100 // the month is on course to reach $5
        thresholdType: 'Forecasted'
        contactEmails: [contactEmail]
      }
    }
  }
}
