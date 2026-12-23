# Part E: Agent and Memory Evaluation

## Agent architecture

The support agent follows four stages:
1. **Perceive:** identify the request, order reference and intent.
2. **Reason:** select the appropriate tool or memory operation.
3. **Act:** call order, compensation, risk, policy or ticket tools.
4. **Observe:** record the result and prepare the response.

The implementation is deterministic Python. It uses the trained ticket classifier,
the refund-risk model and the policy retrieval system; it does not call a paid LLM API.

## Eight-scenario evaluation

| Scenario | Expected result | Passed | Tool actions |
|---|---|---:|---|
| ORD000266 | INR 100 | Yes | perceive, reason, get_order_details, check_delay_compensation, observe |
| ORD000047 | INR 50 | Yes | perceive, reason, get_order_details, check_delay_compensation, observe |
| ORD000009 | INR 50 | Yes | perceive, reason, get_order_details, check_delay_compensation, observe |
| ORD000001 | No late-delivery compensation applies. | Yes | perceive, reason, get_order_details, check_delay_compensation, observe |
| ORD000002 | No late-delivery compensation applies. | Yes | perceive, reason, get_order_details, check_delay_compensation, observe |
| Unknown order | not found | Yes | perceive, reason, get_order_details, observe |
| Malformed ID | invalid format | Yes | perceive, reason, observe |
| Policy question | P02 | Yes | perceive, reason, search_policy, observe |

**Evaluation result: 8/8 scenarios passed.**

### Scenario responses

**ORD000266**

- Input: My order ORD000266 was very late.
- Response: Order ORD000266 was delivered 104 minutes after its promised ETA. Eligible for INR 100 wallet credit.
- Trace actions: perceive, reason, get_order_details, check_delay_compensation, observe

**ORD000047**

- Input: My order ORD000047 was delayed.
- Response: Order ORD000047 was delivered 58 minutes after its promised ETA. Eligible for INR 50 wallet credit.
- Trace actions: perceive, reason, get_order_details, check_delay_compensation, observe

**ORD000009**

- Input: Check my order ORD000009.
- Response: Order ORD000009 was delivered 30 minutes after its promised ETA. Eligible for INR 50 wallet credit.
- Trace actions: perceive, reason, get_order_details, check_delay_compensation, observe

**ORD000001**

- Input: Check my order ORD000001.
- Response: Order ORD000001 was delivered 29 minutes after its promised ETA. No late-delivery compensation applies.
- Trace actions: perceive, reason, get_order_details, check_delay_compensation, observe

**ORD000002**

- Input: Check my order ORD000002.
- Response: Order ORD000002 was delivered 8 minutes after its promised ETA. No late-delivery compensation applies.
- Trace actions: perceive, reason, get_order_details, check_delay_compensation, observe

**Unknown order**

- Input: My order ORD999999 is delayed.
- Response: I could not find order ORD999999. Please check the order ID and try again.
- Trace actions: perceive, reason, get_order_details, observe

**Malformed ID**

- Input: Please check order ORD00026.
- Response: That order ID does not have the expected format. Please provide an ID such as ORD000266.
- Trace actions: perceive, reason, observe

**Policy question**

- Input: What is the refund timeline for card payments?
- Response: According to P02 (Refund Timelines): ## P02 - Refund Timelines
Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.
- Trace actions: perceive, reason, search_policy, observe

## 12-turn conversation evaluation

### Turn 1
- **User:** Hi, I am Aarav from Pune.
- **Agent:** Hello Aarav! How can I help you today?

### Turn 2
- **User:** My order ORD000266 was very late.
- **Agent:** Order ORD000266 was delivered 104 minutes after its promised ETA. Eligible for INR 100 wallet credit.

### Turn 3
- **User:** Will I get any compensation for it?
- **Agent:** Order ORD000266 was delivered 104 minutes after its promised ETA. Eligible for INR 100 wallet credit.

### Turn 4
- **User:** Also what is the refund timeline for UPI?
- **Agent:** According to P02 (Refund Timelines): ## P02 - Refund Timelines
Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.

### Turn 5
- **User:** Can I use two promo codes next time?
- **Agent:** According to P08 (Promo Codes and Discounts): ## P08 - Promo Codes and Discounts
Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers.

### Turn 6
- **User:** How do I change my registered mobile number?
- **Agent:** According to P09 (Account and Mobile Number Changes): ## P09 - Account and Mobile Number Changes
The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification.

### Turn 7
- **User:** Do Gold members get free delivery?
- **Agent:** According to P11 (Gold Membership Benefits): ## P11 - Gold Membership Benefits
Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days.

### Turn 8
- **User:** The app freezes on the cart page.
- **Agent:** According to P10 (App Problems): ## P10 - App Problems
For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number.

### Turn 9
- **User:** What is the cancellation fee after the restaurant accepts?
- **Agent:** According to P07 (Order Cancellation): ## P07 - Order Cancellation
An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.

### Turn 10
- **User:** Is Cash on Delivery allowed for a 2500 rupee order?
- **Agent:** According to P06 (Cash on Delivery Rules): ## P06 - Cash on Delivery Rules
Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.

### Turn 11
- **User:** Remind me which order I complained about and what is my name?
- **Agent:** Your name is Aarav, and the order you mentioned was ORD000266.

### Turn 12
- **User:** What did I ask earlier about changing my number?
- **Agent:** Earlier, in conversation turn 6, you asked: 'How do I change my registered mobile number?'

## Memory evaluation

- Key facts retained: `{'name': 'Aarav', 'city': 'Pune', 'order_id': 'ORD000266'}`
- Total stored messages: 24
- Semantic memory entries: 24
- Context token budget: 150
- Recent-history token count: 107
- Buffer messages omitted by the context budget: 18
- Semantic recall results: 2

### Retrieved earlier turns

- Turn 23, user: What did I ask earlier about changing my number? (similarity: 1.0)
- Turn 24, assistant: Earlier, in conversation turn 6, you asked: 'How do I change my registered mobile number?' (similarity: 0.6772)

## Single-agent versus multi-agent design

- A single agent shares one conversation memory and one routing policy.
- It can invoke all required tools without transferring state between agents.
- A multi-agent design could separate order support, policy retrieval and risk analysis.
- Specialized agents may make individual components easier to develop independently.
- However, multi-agent orchestration adds communication and coordination overhead.
- It also introduces additional failure points and duplicated context.
- For this bounded support workflow, a single agent is simpler and easier to audit.

## Limitations

- Intent routing uses deterministic keyword rules rather than a general-purpose reasoning model.
- Semantic memory uses embedding similarity and can retrieve related but imperfect turns.
- The dataset and policies are synthetic and do not represent live Swiggy customer records.
- Refund-risk predictions are estimates and should not independently determine refund rejection.
