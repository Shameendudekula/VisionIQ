// Subscription cost alerts at 20%, 60% and 100% of the approved billing-currency amount (docs/cloud-deployment.md, "Cost controls").
//
//   az deployment sub create -l swedencentral -f deploy/azure/budget.bicep \
//     -p amount=<approved-integer> contactEmail=<address> startDate=<first day of the current month>T00:00:00Z
//
// A budget only sends email. It never stops or deletes anything: it is NOT a spending cap.
// The hard stop is the Azure for Students spending limit, which must stay enabled (never
// upgrade the subscription to pay-as-you-go).

targetScope = 'subscription'

@description('Where alerts go. Passed at deployment time; never committed.')
param contactEmail string

@description('First day of the current month, e.g. 2027-01-01T00:00:00Z (Azure requires the 1st).')
param startDate string

@description('Monthly amount in the billing currency (INR on the reviewed subscription). Alerts are percentages of it.')
@minValue(1)
param amount int

resource budget 'Microsoft.Consumption/budgets@2023-11-01' = {
  name: 'visioniq-monthly'
  properties: {
    category: 'Cost'
    amount: amount
    timeGrain: 'Monthly'
    timePeriod: { startDate: startDate }
    notifications: {
      actual20Percent: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 20
        thresholdType: 'Actual'
        contactEmails: [contactEmail]
      }
      actual60Percent: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 60
        thresholdType: 'Actual'
        contactEmails: [contactEmail]
      }
      actual100Percent: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 100
        thresholdType: 'Actual'
        contactEmails: [contactEmail]
      }
      forecast100Percent: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 100 // the month is on course to reach the budget
        thresholdType: 'Forecasted'
        contactEmails: [contactEmail]
      }
    }
  }
}
