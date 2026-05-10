require("dotenv").config();

const express = require("express");
const cors = require("cors");
const helmet = require("helmet");
const OpenAI = require("openai");

const app = express();
const port = Number(process.env.PORT || 8787);
let openai = null;

const allowedOrigins = (process.env.ALLOWED_ORIGINS || "")
  .split(",")
  .map((origin) => origin.trim())
  .filter(Boolean);

app.use(helmet({ contentSecurityPolicy: false }));
app.use(express.json({ limit: "1mb" }));
app.use(
  cors({
    origin(origin, callback) {
      if (!origin || allowedOrigins.length === 0 || allowedOrigins.includes(origin)) {
        return callback(null, true);
      }
      return callback(new Error("Origin not allowed by ALLOWED_ORIGINS"));
    },
  }),
);

app.get("/health", (_req, res) => {
  res.json({
    ok: true,
    service: "ghl-ai-underwriter",
    model: process.env.OPENAI_MODEL || "gpt-4.1-mini",
  });
});

app.post("/api/underwrite", async (req, res) => {
  try {
    if (!process.env.OPENAI_API_KEY) {
      return res.status(500).json({
        error: "OPENAI_API_KEY is not configured on the backend.",
      });
    }

    if (!openai) {
      openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
    }

    const payload = normalizePayload(req.body || {});
    const serverMetrics = calculateMetrics(payload.deal);
    const mergedPayload = {
      ...payload,
      metrics: {
        ...serverMetrics,
        ...(payload.metrics || {}),
      },
    };

    const response = await openai.responses.create({
      model: process.env.OPENAI_MODEL || "gpt-4.1-mini",
      input: [
        {
          role: "system",
          content:
            "You are a disciplined commercial real estate underwriter for multifamily and mobile home park acquisitions. You are conservative, specific, and concise. You do not invent missing figures. You clearly separate calculated metrics, assumptions, risks, missing diligence, and recommendation. Return only valid JSON.",
        },
        {
          role: "user",
          content: buildPrompt(mergedPayload),
        },
      ],
    });

    const rawText = response.output_text || "";
    const analysis = parseModelJson(rawText);

    const result = {
      ok: true,
      deal: mergedPayload.deal,
      metrics: mergedPayload.metrics,
      analysis,
      rawText,
      metadata: {
        ...mergedPayload.metadata,
        submittedAt: new Date().toISOString(),
      },
    };

    await maybePostToGhlWebhook(result);

    res.json(result);
  } catch (error) {
    console.error(error);
    res.status(422).json({
      ok: false,
      error: error.message || "Unable to underwrite this deal.",
    });
  }
});

function normalizePayload(body) {
  const deal = body.deal && typeof body.deal === "object" ? body.deal : {};
  const metadata = body.metadata && typeof body.metadata === "object" ? body.metadata : {};

  return {
    deal: {
      dealType: safeString(deal.dealType || deal.deal_type || "multifamily"),
      propertyName: safeString(deal.propertyName || deal.property_name),
      city: safeString(deal.city),
      state: safeString(deal.state),
      units: safeNumber(deal.units),
      lots: safeNumber(deal.lots),
      occupiedUnits: safeNumber(deal.occupiedUnits || deal.occupied_units),
      occupiedLots: safeNumber(deal.occupiedLots || deal.occupied_lots),
      askingPrice: safeNumber(deal.askingPrice || deal.asking_price),
      monthlyRentPerUnit: safeNumber(deal.monthlyRentPerUnit || deal.monthly_rent_per_unit),
      monthlyLotRent: safeNumber(deal.monthlyLotRent || deal.monthly_lot_rent),
      otherMonthlyIncome: safeNumber(deal.otherMonthlyIncome || deal.other_monthly_income),
      annualTaxes: safeNumber(deal.annualTaxes || deal.annual_taxes),
      annualInsurance: safeNumber(deal.annualInsurance || deal.annual_insurance),
      annualUtilities: safeNumber(deal.annualUtilities || deal.annual_utilities),
      annualRepairs: safeNumber(deal.annualRepairs || deal.annual_repairs),
      annualPayroll: safeNumber(deal.annualPayroll || deal.annual_payroll),
      annualManagement: safeNumber(deal.annualManagement || deal.annual_management),
      annualAdmin: safeNumber(deal.annualAdmin || deal.annual_admin),
      annualCapex: safeNumber(deal.annualCapex || deal.annual_capex),
      loanAmount: safeNumber(deal.loanAmount || deal.loan_amount),
      interestRate: safeNumber(deal.interestRate || deal.interest_rate),
      amortizationYears: safeNumber(deal.amortizationYears || deal.amortization_years),
      capRate: safeNumber(deal.capRate || deal.cap_rate),
      exitCapRate: safeNumber(deal.exitCapRate || deal.exit_cap_rate),
      closingCosts: safeNumber(deal.closingCosts || deal.closing_costs),
      immediateCapex: safeNumber(deal.immediateCapex || deal.immediate_capex),
      notes: safeString(deal.notes),
    },
    metrics: body.metrics || {},
    metadata: {
      contactId: safeString(metadata.contactId || metadata.contact_id || body.contactId || body.contact_id),
      opportunityId: safeString(
        metadata.opportunityId || metadata.opportunity_id || body.opportunityId || body.opportunity_id,
      ),
      sourceUrl: safeString(metadata.sourceUrl || metadata.source_url),
    },
  };
}

function calculateMetrics(deal) {
  const rentableCount = deal.dealType === "mobile_home_park" ? deal.lots : deal.units;
  const occupiedCount = deal.dealType === "mobile_home_park" ? deal.occupiedLots : deal.occupiedUnits;
  const monthlyRent = deal.dealType === "mobile_home_park" ? deal.monthlyLotRent : deal.monthlyRentPerUnit;
  const occupancy = rentableCount > 0 ? occupiedCount / rentableCount : 0;
  const grossScheduledIncome = rentableCount * monthlyRent * 12;
  const effectiveRentalIncome = occupiedCount * monthlyRent * 12;
  const otherIncome = deal.otherMonthlyIncome * 12;
  const effectiveGrossIncome = effectiveRentalIncome + otherIncome;
  const operatingExpenses =
    deal.annualTaxes +
    deal.annualInsurance +
    deal.annualUtilities +
    deal.annualRepairs +
    deal.annualPayroll +
    deal.annualManagement +
    deal.annualAdmin;
  const noiBeforeCapex = effectiveGrossIncome - operatingExpenses;
  const noiAfterCapex = noiBeforeCapex - deal.annualCapex;
  const annualDebtService = annualDebtServiceFromLoan(
    deal.loanAmount,
    deal.interestRate,
    deal.amortizationYears,
  );
  const totalCashNeeded = Math.max(deal.askingPrice - deal.loanAmount, 0) + deal.closingCosts + deal.immediateCapex;
  const cashFlowAfterDebt = noiBeforeCapex - annualDebtService;
  const capRate = deal.askingPrice > 0 ? noiBeforeCapex / deal.askingPrice : 0;
  const dscr = annualDebtService > 0 ? noiBeforeCapex / annualDebtService : 0;
  const ltv = deal.askingPrice > 0 ? deal.loanAmount / deal.askingPrice : 0;
  const cashOnCash = totalCashNeeded > 0 ? cashFlowAfterDebt / totalCashNeeded : 0;
  const valueAtMarketCap = deal.capRate > 0 ? noiBeforeCapex / (deal.capRate / 100) : 0;
  const valueAtExitCap = deal.exitCapRate > 0 ? noiBeforeCapex / (deal.exitCapRate / 100) : 0;
  const breakEvenOccupancy =
    grossScheduledIncome > 0
      ? (operatingExpenses + annualDebtService - otherIncome) / grossScheduledIncome
      : 0;

  return {
    rentableCount,
    occupiedCount,
    occupancy,
    grossScheduledIncome,
    effectiveGrossIncome,
    operatingExpenses,
    noiBeforeCapex,
    noiAfterCapex,
    annualDebtService,
    totalCashNeeded,
    cashFlowAfterDebt,
    capRate,
    dscr,
    ltv,
    cashOnCash,
    valueAtMarketCap,
    valueAtExitCap,
    breakEvenOccupancy,
    pricePerRentableUnit: rentableCount > 0 ? deal.askingPrice / rentableCount : 0,
    capexPerRentableUnit: rentableCount > 0 ? deal.immediateCapex / rentableCount : 0,
  };
}

function annualDebtServiceFromLoan(loanAmount, interestRate, amortizationYears) {
  if (!loanAmount || !interestRate || !amortizationYears) return 0;
  const monthlyRate = interestRate / 100 / 12;
  const payments = amortizationYears * 12;
  const monthlyPayment =
    (loanAmount * monthlyRate * Math.pow(1 + monthlyRate, payments)) /
    (Math.pow(1 + monthlyRate, payments) - 1);
  return monthlyPayment * 12;
}

function buildPrompt(payload) {
  return `Underwrite the following deal package and return one JSON object with this shape:
{
  "recommendation": "Pass | Caution | Proceed | Strong",
  "summary": "2-4 sentence plain-English underwriting summary",
  "strengths": ["specific strength"],
  "risks": ["specific risk"],
  "missingData": ["missing diligence item"],
  "sellerQuestions": ["question to ask seller, broker, or borrower"],
  "lenderNotes": ["financing or DSCR note"],
  "assumptionWarnings": ["warning about assumptions"],
  "nextSteps": ["specific next action"],
  "score": 0-100
}

Rules:
- Be conservative and specific.
- Do not claim market rents, sale comps, taxes, or insurance trends unless provided.
- Mention whether this is multifamily or mobile home park specific.
- Use the calculated metrics provided.
- If a metric is weak, explain why.
- If information is missing, say what to verify before LOI.

Deal package:
${JSON.stringify(payload, null, 2)}`;
}

function parseModelJson(text) {
  try {
    return JSON.parse(text);
  } catch (_error) {
    const match = text.match(/\{[\s\S]*\}/);
    if (match) {
      try {
        return JSON.parse(match[0]);
      } catch (_nestedError) {
        return fallbackAnalysis(text);
      }
    }
    return fallbackAnalysis(text);
  }
}

function fallbackAnalysis(text) {
  return {
    recommendation: "Caution",
    summary: text || "The model returned an unstructured response. Review the rawText field.",
    strengths: [],
    risks: ["AI response could not be parsed as JSON."],
    missingData: [],
    sellerQuestions: [],
    lenderNotes: [],
    assumptionWarnings: ["Review raw model output before using this memo."],
    nextSteps: ["Retry underwriting or inspect backend logs."],
    score: 50,
  };
}

async function maybePostToGhlWebhook(result) {
  const webhookUrl = process.env.GHL_RESULT_WEBHOOK_URL;
  if (!webhookUrl) return;

  try {
    await fetch(webhookUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source: "ghl-ai-underwriter",
        deal: result.deal,
        metrics: result.metrics,
        analysis: result.analysis,
        metadata: result.metadata,
      }),
    });
  } catch (error) {
    console.warn("Unable to post underwriting result to GHL webhook:", error.message);
  }
}

function safeString(value) {
  if (value === undefined || value === null) return "";
  return String(value).slice(0, 5000);
}

function safeNumber(value) {
  if (value === undefined || value === null || value === "") return 0;
  const normalized = Number(String(value).replace(/[$,%\s,]/g, ""));
  return Number.isFinite(normalized) ? normalized : 0;
}

app.listen(port, "0.0.0.0", () => {
  console.log(`GHL AI Underwriter backend listening on ${port}`);
});
