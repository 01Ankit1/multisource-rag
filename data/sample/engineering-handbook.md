# Engineering Handbook

## Deployment policy

All production deploys require a passing CI run and one approving review. Deploys are
frozen between 18:00 and 09:00 IST on weekdays and all day at weekends, except for
incident remediation, which is exempt with an on-call lead's approval.

Rollback is the first response to a production incident, not a fix-forward patch. The
target time from alert to rollback decision is under ten minutes.

## On-call

On-call rotations run for one week, Monday to Monday. The primary responder acknowledges
a page within five minutes; the secondary is paged automatically after ten minutes with
no acknowledgement.

Every Sev-1 and Sev-2 incident requires a written postmortem within three working days.
Postmortems are blameless and must list at least one concrete follow-up action with an
owner.

## Service level objectives

The checkout API targets 99.95% availability measured monthly, with a p99 latency budget
of 400 milliseconds. The search API targets 99.9% availability and a p99 of 800
milliseconds.

Error budget policy: if a service burns more than half its monthly error budget, feature
work pauses until reliability work brings the burn rate back under target.
