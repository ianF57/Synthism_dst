"""Curated, provenance-labelled local-context passages.

Every passage is copied from a public GCRO QoL 7 Data Brief (2024).  Sentences
that report the four target attitude items, or their answer distributions, are
removed so the local-context condition cannot see the benchmark answer.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "context_passages.json"

PASSAGES = [
    # D1 life satisfaction: material conditions, not the life-satisfaction item.
    {
        "id": "D1-P1",
        "domain": "D1_life_satisfaction",
        "source": "GCRO Data Brief 13: Poverty and inequality (2024)",
        "page": 16,
        "text": (
            "A comparison of the three metropolitan municipalities shows that the City of "
            "Johannesburg (13%) has the lowest proportion of households below the food poverty "
            "line in QoL 7 (2023/24), compared to 17% and 19% in the City of Ekurhuleni and City "
            "of Tshwane, respectively. In the Sedibeng District Municipality, the proportion of "
            "households below the food poverty line was lowest in Midvaal and highest in Emfuleni. "
            "In the West Rand District Municipality, food poverty is greatest in Rand West City and "
            "Merafong City, while Mogale City fared better than the other two."
        ),
        "municipalities": [
            "City of Johannesburg", "City of Ekurhuleni", "City of Tshwane", "Emfuleni",
            "Lesedi", "Midvaal", "Merafong", "Mogale City", "Rand West",
        ],
    },
    {
        "id": "D1-P2",
        "domain": "D1_life_satisfaction",
        "source": "GCRO Data Brief 13: Poverty and inequality (2024)",
        "page": 28,
        "text": (
            "A larger proportion of the population in Gauteng is concentrated in the three "
            "metropolitan areas, namely the City of Ekurhuleni (27%), City of Johannesburg (32%) "
            "and the City of Tshwane (27%). In terms of income share, Ekurhuleni accounts for 21% "
            "of income, the City of Johannesburg for 37% and the City of Tshwane for 30%. With 89% "
            "of all income concentrated in the three metro municipalities, the six smaller local "
            "municipalities contribute about 11% of overall Gauteng income."
        ),
        "municipalities": [
            "City of Johannesburg", "City of Ekurhuleni", "City of Tshwane", "Emfuleni",
            "Lesedi", "Midvaal", "Merafong", "Mogale City", "Rand West",
        ],
    },
    {
        "id": "D1-P3",
        "domain": "D1_life_satisfaction",
        "source": "GCRO Data Brief 20: Inclusive economies (2024)",
        "page": 9,
        "text": (
            "South Africa is currently facing a low-growth economy. Gauteng had an annual average "
            "growth rate of 0.93% between 2014 and 2022. The official unemployment rate for Gauteng "
            "was 22.6% in the first quarter of 2008 and the expanded rate was 26.7%; by the second "
            "quarter of 2024 the official rate stood at 35.1% and the expanded rate at 39.2%. "
            "Low growth and rising unemployment make it harder for households to earn incomes."
        ),
        "municipalities": [],
    },
    # D2 trust in national government: governance context, not trust items.
    {
        "id": "D2-P1",
        "domain": "D2_trust_national_government",
        "source": "GCRO Data Brief 13: Poverty and inequality (2024)",
        "page": 10,
        "text": (
            "Gauteng contains three metropolitan municipalities (City of Ekurhuleni, City of "
            "Johannesburg and City of Tshwane), the Sedibeng District Municipality (Emfuleni, "
            "Lesedi and Midvaal) and the West Rand District Municipality (Merafong City, Mogale "
            "City and Rand West City). Household income per capita differs markedly across these "
            "municipalities and is closely linked to access to essential resources and services."
        ),
        "municipalities": [
            "City of Johannesburg", "City of Ekurhuleni", "City of Tshwane", "Emfuleni",
            "Lesedi", "Midvaal", "Merafong", "Mogale City", "Rand West",
        ],
    },
    {
        "id": "D2-P2",
        "domain": "D2_trust_national_government",
        "source": "GCRO Data Brief 15: Government performance (2024)",
        "page": 9,
        "text": (
            "Over the years of the democratic era, initial widespread legitimacy and approval for "
            "national and provincial governments gave way to a gradual decline and then a sharp "
            "drop in recent years. Fieldwork for the seventh QoL survey was completed just weeks "
            "before South Africa commemorated 30 years of democracy and before the 29 May 2024 "
            "national and provincial elections. The data therefore cannot be taken as a view on "
            "the Government of National Unity or the Gauteng Government of Provincial Unity."
        ),
        "municipalities": [],
    },
    {
        "id": "D2-P3",
        "domain": "D2_trust_national_government",
        "source": "GCRO Data Brief 15: Government performance (2024)",
        "page": 16,
        "text": (
            "Loadshedding dramatically reshaped reliance on the publicly owned electricity grid "
            "and opened new axes of inequality. Wealthier households can shield themselves from "
            "interruptions by buying generators or solar systems; poorer households cannot. The "
            "spatial pattern of households that already have solar photovoltaic systems, inverters "
            "or generators mirrors the distribution of wealth across Gauteng."
        ),
        "municipalities": [],
    },
    # D3 water services: access and supply context, not satisfaction items.
    {
        "id": "D3-P1",
        "domain": "D3_basic_services_water",
        "source": "GCRO Data Brief 14: Basic services (2024)",
        "page": 19,
        "text": (
            "In 2023/24, 93% of respondents said that they have access to adequate sanitation, "
            "defined as a flush toilet, a chemical toilet or a pit latrine with a ventilation pipe. "
            "Access to adequate sanitation does not vary much between municipalities: the highest "
            "level is in Ekurhuleni at 98%, while Tshwane has the lowest proportion at 83%. Access "
            "has increased in most municipalities except Tshwane and Lesedi."
        ),
        "municipalities": [
            "City of Johannesburg", "City of Ekurhuleni", "City of Tshwane", "Emfuleni",
            "Lesedi", "Midvaal", "Merafong", "Mogale City", "Rand West",
        ],
    },
    {
        "id": "D3-P2",
        "domain": "D3_basic_services_water",
        "source": "GCRO Data Brief 22: Environment (2024)",
        "page": 8,
        "text": (
            "Gauteng confronts water-security challenges, including the need to balance demand for "
            "limited water resources, ensure access for all residents, address pollution and "
            "flooding, and meet infrastructural upgrade requirements. In October 2022 Rand Water, "
            "the region's bulk provider, imposed level 2 water restrictions to manage a shortfall "
            "of supply to municipal reservoirs. Water supply issues were also experienced during "
            "intense loadshedding in 2022 and 2023, affecting many communities."
        ),
        "municipalities": [],
    },
    {
        "id": "D3-P3",
        "domain": "D3_basic_services_water",
        "source": "GCRO Data Brief 14: Basic services (2024)",
        "page": 9,
        "text": (
            "The Quality of Life Survey series provides insight into trends in household access to "
            "water, sanitation, refuse removal and energy sources. In this brief, piped water refers "
            "to a piped connection in the dwelling or yard, and adequate sanitation refers to a "
            "flush toilet, chemical toilet or ventilated pit latrine. Access to the four basic "
            "services in Gauteng has remained high and stable since 2011, although the proportion "
            "using electricity for lighting and receiving weekly refuse removal has changed."
        ),
        "municipalities": [],
    },
    # D4 money available: cost of living and income context, not the money item.
    {
        "id": "D4-P1",
        "domain": "D4_household_financial_situation",
        "source": "GCRO Data Brief 20: Inclusive economies (2024)",
        "page": 24,
        "text": (
            "Although the cost of living has been a longstanding challenge for many households, "
            "post-pandemic inflation, high interest rates and constrained income growth have "
            "exacerbated the situation. Households face significant challenges in making ends meet "
            "on a day-to-day basis and in meeting longer-term goals of saving and building assets. "
            "The amount of money spent by a household on transport increases with income."
        ),
        "municipalities": [],
    },
    {
        "id": "D4-P2",
        "domain": "D4_household_financial_situation",
        "source": "GCRO Data Brief 13: Poverty and inequality (2024)",
        "page": 28,
        "text": (
            "An examination of population and income shares across Gauteng's municipalities shows "
            "the extent of spatial household income inequality. The three metropolitan areas hold "
            "most of the province's population: City of Ekurhuleni (27%), City of Johannesburg "
            "(32%) and City of Tshwane (27%). The six smaller local municipalities contribute "
            "little to overall Gauteng income, and low Gini coefficients in some of them occur at "
            "very low levels of average income."
        ),
        "municipalities": [
            "City of Johannesburg", "City of Ekurhuleni", "City of Tshwane", "Emfuleni",
            "Lesedi", "Midvaal", "Merafong", "Mogale City", "Rand West",
        ],
    },
    {
        "id": "D4-P3",
        "domain": "D4_household_financial_situation",
        "source": "GCRO Data Brief 12: Overview (2024)",
        "page": 9,
        "text": (
            "Many households across the income spectrum have been finding it difficult to get by "
            "financially. In Gauteng, poverty rates peaked in QoL 6 (2020/21) during the pandemic "
            "and have fallen since, but remain substantially higher than before the pandemic. "
            "Almost a third of households (32%) live below the upper-bound poverty line of R1 558 "
            "per person per month. A major driver of poverty is unemployment."
        ),
        "municipalities": [],
    },
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(PASSAGES, indent=2, ensure_ascii=False))
    print(f"{len(PASSAGES)} curated passages -> {OUT}")


if __name__ == "__main__":
    main()
