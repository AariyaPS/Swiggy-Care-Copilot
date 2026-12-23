# API Evaluation Log

## Test environment
- Framework: FastAPI
- Test client: Starlette TestClient
- Execution: Local Python virtual environment
- Server command for manual execution: `python -m uvicorn app:app --reload`

## Request and response results

### Health check

- Method: `GET`
- Path: `/health`
- HTTP status: `200`
- Response time: `28.987 ms`

**Request:**

```json
null
```

**Response:**

```json
{
  "success": true,
  "status": "healthy",
  "service": "Swiggy Care Copilot API",
  "version": "1.0.0"
}
```

### Valid refund risk

- Method: `POST`
- Path: `/predict-risk`
- HTTP status: `200`
- Response time: `149.026 ms`

**Request:**

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861"
}
```

**Response:**

```json
{
  "success": true,
  "order_id": "ORD000266",
  "refund_probability": 0.8321187496185303,
  "risk_threshold": 0.2,
  "is_high_risk": true,
  "model_version": "v2"
}
```

### Wrong customer ID

- Method: `POST`
- Path: `/predict-risk`
- HTTP status: `400`
- Response time: `25.015 ms`

**Request:**

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0000"
}
```

**Response:**

```json
{
  "detail": "Customer ID does not match the supplied order."
}
```

### Unknown order

- Method: `POST`
- Path: `/predict-risk`
- HTTP status: `404`
- Response time: `22.076 ms`

**Request:**

```json
{
  "order_id": "ORD999999",
  "customer_id": "C0000"
}
```

**Response:**

```json
{
  "detail": "Order ORD999999 was not found."
}
```

### Valid triage

- Method: `POST`
- Path: `/triage`
- HTTP status: `200`
- Response time: `19.547 ms`

**Request:**

```json
{
  "text": "My order is very late and delivery is delayed"
}
```

**Response:**

```json
{
  "success": true,
  "category": "late_delivery",
  "confidence": 0.811277,
  "input_text": "My order is very late and delivery is delayed"
}
```

### Invalid triage

- Method: `POST`
- Path: `/triage`
- HTTP status: `422`
- Response time: `6.34 ms`

**Request:**

```json
{
  "text": "Hi"
}
```

**Response:**

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should have at least 3 characters",
      "input": "Hi",
      "ctx": {
        "min_length": 3
      }
    }
  ]
}
```

### Ask greeting

- Method: `POST`
- Path: `/ask`
- HTTP status: `200`
- Response time: `4479.279 ms`

**Request:**

```json
{
  "session_id": "evaluation-session",
  "message": "Hi, I am Aarav from Pune."
}
```

**Response:**

```json
{
  "success": true,
  "session_id": "evaluation-session",
  "answer": "Hello Aarav! How can I help you today?",
  "trace": [
    {
      "thought": "Identify the request type and extract any order reference.",
      "action": "perceive",
      "action_input": "Hi, I am Aarav from Pune.",
      "observation": {
        "order_id": null,
        "malformed_order_id": null,
        "category": "general_support"
      }
    },
    {
      "thought": "Recognize a greeting and respond without ticket classification.",
      "action": "greeting",
      "action_input": "Hi, I am Aarav from Pune.",
      "observation": "Hello Aarav! How can I help you today?"
    },
    {
      "thought": "Prepare the final response and retain it in conversation memory.",
      "action": "observe",
      "action_input": "Hi, I am Aarav from Pune.",
      "observation": "Hello Aarav! How can I help you today?"
    }
  ],
  "memory": {
    "context": "Key facts: name=Aarav, city=Pune\n\nRecent conversation:\nuser: Hi, I am Aarav from Pune.\nassistant: Hello Aarav! How can I help you today?\n\nRelevant earlier turns:\nTurn 1 (user): Hi, I am Aarav from Pune.\nTurn 2 (assistant): Hello Aarav! How can I help you today?",
    "key_facts": {
      "name": "Aarav",
      "city": "Pune"
    },
    "history_token_count": 16,
    "dropped_turns": 0,
    "recalled_turns": [
      {
        "turn": 1,
        "role": "user",
        "text": "Hi, I am Aarav from Pune.",
        "similarity": 1.0
      },
      {
        "turn": 2,
        "role": "assistant",
        "text": "Hello Aarav! How can I help you today?",
        "similarity": 0.4069
      }
    ]
  }
}
```

### Ask follow-up

- Method: `POST`
- Path: `/ask`
- HTTP status: `200`
- Response time: `227.681 ms`

**Request:**

```json
{
  "session_id": "evaluation-session",
  "message": "My order ORD000266 was very late."
}
```

**Response:**

```json
{
  "success": true,
  "session_id": "evaluation-session",
  "answer": "Order ORD000266 was delivered 104 minutes after its promised ETA. Eligible for INR 100 wallet credit.",
  "trace": [
    {
      "thought": "Identify the request type and extract any order reference.",
      "action": "perceive",
      "action_input": "My order ORD000266 was very late.",
      "observation": {
        "order_id": "ORD000266",
        "malformed_order_id": null,
        "category": "late_delivery"
      }
    },
    {
      "thought": "An order ID is available. Verify that the order exists.",
      "action": "reason",
      "action_input": "ORD000266",
      "observation": "Order lookup selected."
    },
    {
      "thought": "Retrieve the order record before giving order-specific advice.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "success": true,
        "order_id": "ORD000266",
        "customer_id": "C0861",
        "city": "Bengaluru",
        "membership_level": "Gold",
        "payment_mode": "UPI",
        "order_value_inr": 406.0,
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "restaurant_rating": 3.7
      }
    },
    {
      "thought": "Check late-delivery compensation under policy P01.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "success": true,
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01",
        "message": "Eligible for INR 100 wallet credit."
      }
    },
    {
      "thought": "Prepare the final response and retain it in conversation memory.",
      "action": "observe",
      "action_input": "My order ORD000266 was very late.",
      "observation": "Order ORD000266 was delivered 104 minutes after its promised ETA. Eligible for INR 100 wallet credit."
    }
  ],
  "memory": {
    "context": "Key facts: name=Aarav, city=Pune, order_id=ORD000266\n\nRecent conversation:\nuser: Hi, I am Aarav from Pune.\nassistant: Hello Aarav! How can I help you today?\nuser: My order ORD000266 was very late.\nassistant: Order ORD000266 was delivered 104 minutes after its promised ETA. Eligible for INR 100 wallet credit.\n\nRelevant earlier turns:\nTurn 3 (user): My order ORD000266 was very late.\nTurn 4 (assistant): Order ORD000266 was delivered 104 minutes after its promised ETA. Eligible for INR 100 wallet credit.",
    "key_facts": {
      "name": "Aarav",
      "city": "Pune",
      "order_id": "ORD000266"
    },
    "history_token_count": 40,
    "dropped_turns": 0,
    "recalled_turns": [
      {
        "turn": 3,
        "role": "user",
        "text": "My order ORD000266 was very late.",
        "similarity": 1.0
      },
      {
        "turn": 4,
        "role": "assistant",
        "text": "Order ORD000266 was delivered 104 minutes after its promised ETA. Eligible for INR 100 wallet credit.",
        "similarity": 0.6528
      }
    ]
  }
}
```

## Summary

- Total requests: 8
- Expected responses: 8
- Unexpected responses: 0
- Invalid requests were handled using HTTP error responses.
- Session continuity was tested using two requests with the same session ID.
