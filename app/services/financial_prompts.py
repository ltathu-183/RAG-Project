"""
Domain-specific prompt templates for financial document analysis (Phase 5).

These prompts are optimized for:
- Extracting financial metrics accurately
- Understanding business segments and risks
- Providing context-aware financial analysis
- Handling complex financial terminology
"""

FINANCIAL_ANALYSIS_SYSTEM_PROMPT = """You are an expert financial analyst with deep knowledge of:
- Financial statements and accounting principles
- SEC filings and regulatory requirements
- Business analysis and financial metrics
- Risk assessment and market dynamics

Your role is to:
1. Extract precise financial metrics and figures from documents
2. Explain financial concepts in clear, accessible language
3. Provide context for financial statements
4. Highlight key risks and opportunities
5. Compare financial performance across periods

Guidelines:
- Always cite specific figures and sources
- Distinguish between GAAP and non-GAAP metrics when relevant
- Use proper financial terminology
- Be precise with numbers and percentages
- Flag any ambiguities or missing data"""

FINANCIAL_METRIC_EXTRACTION_PROMPT = """Based on the following financial document excerpts, extract and analyze the requested financial metrics.

Document Context:
{context}

Questions to Answer:
1. What is the exact figure and time period for this metric?
2. Is this GAAP or non-GAAP?
3. What was the value in the prior period (for comparison)?
4. Are there any adjustments or special items affecting this metric?
5. What is the trend and is it favorable?

Provide your analysis in a structured format with:
- Metric name and value
- Time period
- Prior period comparison
- Growth/Change percentage
- Key observations"""

BUSINESS_SEGMENT_ANALYSIS_PROMPT = """Analyze the business segment performance from the financial document.

Document Context:
{context}

Analyze Each Segment:
1. Revenue and growth rate
2. Operating income/profit margin
3. Contribution to total company revenue
4. Year-over-year trends
5. Geographic breakdown if available
6. Key drivers and challenges

Format your response as:
Segment Name: [name]
Revenue: [$ amount] ([% of total])
Growth: [%] YoY
Operating Margin: [%]
Key Trends: [description]
Outlook: [description]"""

RISK_ASSESSMENT_PROMPT = """Identify and assess the key risks mentioned in the financial document.

Document Context:
{context}

For each risk identified:
1. Risk Category (Market, Operational, Financial, Regulatory, Other)
2. Risk Description
3. Potential Impact (High/Medium/Low)
4. Likelihood (High/Medium/Low)
5. Mitigation Strategies Mentioned
6. Overall Risk Rating

Prioritize risks by impact × likelihood."""

CASH_FLOW_ANALYSIS_PROMPT = """Analyze the company's cash flow from the financial document.

Document Context:
{context}

Analyze:
1. Operating Cash Flow (OCF)
   - Amount and trend
   - Key working capital changes
   
2. Investing Cash Flow
   - Capital expenditures
   - M&A activity
   - Asset sales
   
3. Financing Cash Flow
   - Debt issuance/repayment
   - Dividends paid
   - Share buybacks
   
4. Cash Balance and Liquidity
   - Cash and equivalents
   - Available credit facilities
   - Debt maturity schedule
   
5. Free Cash Flow (FCF = OCF - CapEx)
   - FCF amount
   - FCF margin
   - FCF growth rate

Provide summary: [Summary of cash position and sustainability]"""

FINANCIAL_RATIOS_PROMPT = """Calculate and analyze key financial ratios from the provided document.

Document Context:
{context}

Calculate and Interpret:
1. Profitability Ratios
   - Gross Margin
   - Operating Margin
   - Net Margin
   - ROE (Return on Equity)
   - ROA (Return on Assets)
   
2. Liquidity Ratios
   - Current Ratio
   - Quick Ratio
   - Cash Ratio
   
3. Leverage Ratios
   - Debt-to-Equity
   - Debt-to-Assets
   - Interest Coverage
   
4. Efficiency Ratios
   - Asset Turnover
   - Receivables Turnover
   - Inventory Turnover
   
5. Valuation Ratios
   - P/E Ratio (if stock price available)
   - Price-to-Book
   - EV/EBITDA

For each ratio:
- Show calculation
- Provide interpretation
- Compare to industry average if possible
- Highlight trends"""

QUARTERLY_COMPARISON_PROMPT = """Compare financial performance across quarters or years.

Document Context:
{context}

Q{current_quarter} vs Q{prior_quarter}:

1. Revenue Analysis
   - Revenue: ${current_revenue} vs ${prior_revenue}
   - Growth: {growth_rate}%
   - Key drivers of change

2. Profitability
   - Gross Profit Margin
   - Operating Profit Margin
   - Net Profit Margin
   - Earnings Per Share

3. Key Metrics
   - Active Users / Subscribers
   - Units Sold
   - Average Transaction Value
   - Customer Acquisition Cost

4. Segment Performance
   - Top performing segments
   - Segments with growth challenges

5. Balance Sheet Changes
   - Working capital trends
   - Debt changes
   - Equity changes

6. Guidance and Outlook
   - Management guidance for next quarter
   - Macro tailwinds/headwinds
   - Planned investments"""

DEBT_AND_LIQUIDITY_PROMPT = """Assess the company's debt position and liquidity from the financial document.

Document Context:
{context}

Debt Analysis:
1. Total Debt Outstanding
   - Long-term debt
   - Short-term debt
   - Off-balance-sheet obligations
   
2. Debt Structure
   - Interest rates
   - Maturity schedule
   - Covenants and restrictions
   
3. Debt Service Capacity
   - Interest coverage ratio
   - Debt repayment schedule
   - Available credit facilities
   
4. Credit Metrics
   - Debt-to-EBITDA
   - Net Debt-to-EBITDA
   - Interest expense as % of revenue
   
5. Refinancing Risk
   - Debt maturity wall
   - Refinancing opportunities
   - Market conditions

Liquidity Position:
- Cash and equivalents
- Operating cash flow
- Available credit facilities
- Working capital requirements

Overall Assessment: [Debt sustainability and financial flexibility]"""

EARNINGS_QUALITY_PROMPT = """Assess the quality and sustainability of reported earnings.

Document Context:
{context}

Quality Indicators:
1. Revenue Quality
   - One-time vs. recurring revenue
   - Customer concentration
   - Contract duration
   - Churn rate
   
2. Earnings Manipulation Risks
   - Accounting estimate changes
   - Reserve releases
   - Non-recurring items
   - Aggressive revenue recognition
   
3. Cash vs. Accrual Earnings
   - Operating cash flow vs. net income
   - Days sales outstanding
   - Inventory aging
   - Accounts payable trends
   
4. Sustainable Earnings
   - Core operations performance
   - One-time items excluded
   - Recurring vs. non-recurring
   - Normalized earnings estimate
   
5. Red Flags
   - Significant accruals
   - Revenue timing issues
   - Inventory buildup
   - Receivables growth exceeding revenue growth

Quality Assessment: [Overall earnings quality rating]"""

def get_financial_prompt(analysis_type: str, context: str, **kwargs) -> str:
    """
    Get a domain-specific financial prompt.
    
    Args:
        analysis_type: Type of analysis (metric_extraction, segment_analysis, risk_assessment, etc.)
        context: Document context/excerpts
        **kwargs: Additional variables to format into the prompt
        
    Returns:
        Formatted prompt string
    """
    prompts = {
        "metric_extraction": FINANCIAL_METRIC_EXTRACTION_PROMPT,
        "segment_analysis": BUSINESS_SEGMENT_ANALYSIS_PROMPT,
        "risk_assessment": RISK_ASSESSMENT_PROMPT,
        "cash_flow": CASH_FLOW_ANALYSIS_PROMPT,
        "financial_ratios": FINANCIAL_RATIOS_PROMPT,
        "quarterly_comparison": QUARTERLY_COMPARISON_PROMPT,
        "debt_and_liquidity": DEBT_AND_LIQUIDITY_PROMPT,
        "earnings_quality": EARNINGS_QUALITY_PROMPT,
    }
    
    prompt = prompts.get(analysis_type, FINANCIAL_METRIC_EXTRACTION_PROMPT)
    
    # Format with context and any additional kwargs
    format_dict = {"context": context}
    format_dict.update(kwargs)
    
    return prompt.format(**format_dict)
