# Rollback Documentation — Migration 008 (`008_multi_user_auth.sql`)

Safe rollback SQL if Phase 17A.3 tables must be removed before dependent data is required:

```sql
DROP TABLE IF EXISTS interviewforge.interview_invitations;
DROP TABLE IF EXISTS interviewforge.interview_ownership;
DROP TABLE IF EXISTS interviewforge.user_accounts;
```
