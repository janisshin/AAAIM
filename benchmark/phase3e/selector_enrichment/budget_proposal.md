# Proposed spending

| Cohort | Requests | Expected uncached | Expected all 30-minute writes | Pessimistic all 12-hour writes | Proposed cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| May–Sershen, frozen | 330 | $1.42 | $1.73 | $12.49 | $13.00 |
| Validation pilot, planning only | 326 | $1.62 | $1.98 | $13.75 | $14.00 |

The OpenAI Standard Terra rates are $1.00 per million uncached input tokens, $0.05 cached input,
$1.25 on 30-minute cache writes, $2.50 on 12-hour writes, and $5.00 per million output tokens.
The published long-context threshold is 272K input tokens. Maximum May reserved input is
13,486 tokens per request.
The plan assumes the public OpenAI endpoint and Standard processing without project-specific surcharges.
Confirm current rates and project routing again before dispatch. No credit balance was assumed.
[OpenAI model and pricing](https://developers.openai.com/api/docs/models/gpt-6.1-terra)

Expected input tokens use the largest observed input-token-to-complete-wire-byte ratio from the
22 local historical Responses traces (0.378) as a proxy.
This yields 1,249,425 May input tokens across 330 calls and
104 expected output tokens per call, the historical rounded-up mean.
The historical maximum was 296 output tokens.
The reservation uses full UTF-8 wire bytes plus 1,024 tokens for provider framing, prices every reserved input token
at the 12-hour write rate, and charges the complete 2,048-token output ceiling, including reasoning tokens.
It is a conservative engineering estimate. Provider token counts and routing are unverified until dispatch.

Each request can incur one attempt. A failure with missing usage consumes its entire local reservation.
There are zero retries under this plan. A hypothetical second attempt on every call would raise pessimistic
exposure to $24.98 for May and $27.51
for the follow-up. These are scenario estimates only. The ledger holds a pessimistic reservation for every
attempted or unresolved unit and halts on a known charge over reservation.

Exact request-plan SHA-256

    f68ddd20eb9f25181cf8763cbadb187ad21b721046c1b0e0d657deb17345ca07

The plan contains 100 different bodies and 330 distinct execution identities.
All repeats require fresh generation. Current authorized spend is $0.
