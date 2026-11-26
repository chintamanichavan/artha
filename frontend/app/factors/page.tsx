'use client'

import { useMemo } from 'react'
import Link from 'next/link'
import LoadError from '@/components/LoadError'
import { useResource } from '@/lib/useResource'
import { ChartLegend, HBarList, TimeSeriesChart, type Series } from '@/components/quantviz'

interface Gate { style: string; threshold: number | null; corr: number; passed: boolean; months: number; sharpe: number | null }
interface StyleSeries { benchmark: string; months: string[]; ours: (number | null)[]; theirs: (number | null)[]; corr: number }
interface Stats { months: number; return: number; vol: number; sharpe: number; worst_fall: number }
interface Result { month: string; net_return: number; gross_return: number; cost: number; financing: number; positions_moved_since: number }
interface Summary {
  known_by: string
  gates: Gate[]
  styles: Record<string, StyleSeries>
  book: {
    months: string[]; gross: number[]; net: number[]
    stats: Record<'all' | 'since_2016', { gross: Stats; net: Stats }>
    costs_a_year: { trading: number; trading_10m: number; financing: number }
    leverage: number
  }
  live: {
    decided: string; month: string; earned: boolean; styles: string[]; weights: Record<string, number>
    leverage: number; long: number; short: number; count: number; top: { symbol: string; position: number }[]
  }
  record: { start: string; needed: number; decisions: number; results: Result[]; growth: number | null }
}

const STYLE_NAME: Record<string, string> = { tsmom: 'Trend', momentum: 'Momentum', value: 'Value' }
const pct = (x: number | null | undefined, d = 1) => (x === null || x === undefined ? '—' : `${(x * 100).toFixed(d)}%`)
const signedPct = (x: number, d = 1) => `${x >= 0 ? '+' : ''}${(x * 100).toFixed(d)}%`
const monthDate = (m: string) => `${m.slice(0, 4)}-${m.slice(4, 6)}-01`
// Built in local time: "2026-11-01" alone parses as UTC midnight, which is
// still 31 October west of Greenwich.
const monthLabel = (m: string) => new Date(Number(m.slice(0, 4)), Number(m.slice(4, 6)) - 1, 1)
  .toLocaleDateString([], { month: 'long', year: 'numeric' })

/** Growth of $1 from monthly returns, skipping months with no return. */
function growth(months: string[], rets: (number | null)[]) {
  let w = 1
  const out: { t: string; v: number }[] = []
  months.forEach((m, i) => {
    const r = rets[i]
    if (r === null || r === undefined) return
    w *= 1 + r
    out.push({ t: monthDate(m), v: w })
  })
  return out
}

function StyleCard({ name, s }: { name: string; s: StyleSeries }) {
  const both = s.months.map((m, i) => ({ m, a: s.ours[i], b: s.theirs[i] })).filter(x => x.a !== null && x.b !== null)
  const series: Series[] = [
    { label: `Ours (${STYLE_NAME[name]})`, points: growth(both.map(x => x.m), both.map(x => x.a)), cls: 'stroke-foreground' },
    { label: s.benchmark, points: growth(both.map(x => x.m), both.map(x => x.b)), cls: 'stroke-sky-500', dash: '4 3' },
  ]
  return (
    <div className="news-card px-4 py-3">
      <div className="flex items-baseline justify-between">
        <p className="text-[15px] font-semibold">{STYLE_NAME[name]}</p>
        <p className="text-[12px] text-muted-foreground tabular-nums">correlation {s.corr.toFixed(2)}</p>
      </div>
      <p className="text-[11px] text-muted-foreground mb-2">Growth of $1 over T-bills, against {s.benchmark}</p>
      <TimeSeriesChart series={series} H={170} />
      <ChartLegend items={series.map(x => ({ label: x.label, cls: x.cls, dash: !!x.dash }))} />
    </div>
  )
}

function StatsTable({ stats }: { stats: Summary['book']['stats'] }) {
  const rows: [string, Stats][] = [
    ['Before costs, all months', stats.all.gross], ['After costs, all months', stats.all.net],
    ['Before costs, since 2016', stats.since_2016.gross], ['After costs, since 2016', stats.since_2016.net],
  ]
  return (
    <table className="w-full text-[13px] tabular-nums">
      <thead>
        <tr className="text-[11px] text-muted-foreground text-left">
          <th className="font-normal pb-2"></th>
          <th className="font-normal pb-2 text-right" title="Average a year, over the T-bill">Return</th>
          <th className="font-normal pb-2 text-right">Volatility</th>
          <th className="font-normal pb-2 text-right">Sharpe</th>
          <th className="font-normal pb-2 text-right">Worst fall</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(([label, s]) => (
          <tr key={label} className="border-t border-border/60">
            <td className="py-1.5 pr-3">{label}</td>
            <td className="py-1.5 text-right">{signedPct(s.return)}</td>
            <td className="py-1.5 text-right">{pct(s.vol)}</td>
            <td className="py-1.5 text-right">{s.sharpe.toFixed(2)}</td>
            <td className="py-1.5 text-right">{pct(s.worst_fall, 0)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export default function FactorsPage() {
  const { data, loading, refreshing, error, reload } = useResource<Summary>('/api/factors')

  const bookSeries = useMemo<Series[]>(() => data ? [
    { label: 'After costs ($100k book)', points: growth(data.book.months, data.book.net), cls: 'stroke-foreground', fill: 'fill-foreground/5' },
    { label: 'Before costs', points: growth(data.book.months, data.book.gross), cls: 'stroke-sky-500', dash: '4 3' },
  ] : [], [data])

  return (
    <div className="px-4 sm:px-6 lg:px-10 xl:px-14 py-8">
      <header className="mb-6">
        <p className="news-section-label">AQR-style factors, traded on paper</p>
        <h1 className="mt-1 text-3xl sm:text-4xl font-bold tracking-tight leading-none">Factors</h1>
        {data && (
          <p className="text-xs text-muted-foreground mt-2 tabular-nums">
            Built from data stored by {new Date(data.known_by).toLocaleString()}
          </p>
        )}
        <p className="text-[13px] mt-2 max-w-2xl">
          Five styles from AQR&apos;s research, each rebuilt here and checked against AQR&apos;s own published series
          before it could join. Three passed. They are held at equal risk, scaled to 10% volatility, and traded on
          paper once a month. The backtest only shows the build matches AQR; a twelve-month forward record decides.
        </p>
      </header>

      {error && !data && <LoadError message={error} onRetry={reload} retrying={refreshing || loading} />}
      {!data && !error && <div className="news-card h-96 animate-pulse bg-muted/30" />}

      {data && (
        <>
          <div className="news-card px-4 py-3 mb-3">
            <p className="text-[11px] text-muted-foreground">This month&apos;s book</p>
            <p className="text-[15px] mt-1">
              Decided at the close of <b>{data.live.decided}</b> for <b>{monthLabel(data.live.month)}</b>:{' '}
              {data.live.count} positions at {data.live.leverage.toFixed(2)}× scale,{' '}
              <span className="tabular-nums">${data.live.long.toFixed(2)} long and ${data.live.short.toFixed(2)} short</span> per $1.
            </p>
            <p className="text-[12px] text-muted-foreground mt-1 tabular-nums">
              Style weights: {Object.entries(data.live.weights).map(([k, v]) => `${STYLE_NAME[k] ?? k} ${pct(v, 0)}`).join(' · ')}
            </p>
            <p className="text-[12px] mt-2 tabular-nums">
              {data.record.results.length === 0
                ? <>Forward record starts {data.record.start}: 0 of {data.record.needed} months.</>
                : <>Forward record: {data.record.results.length} of {data.record.needed} months,
                    {' '}<b>{signedPct((data.record.growth ?? 1) - 1)}</b> over T-bills after costs.</>}
            </p>
          </div>

          <div className="news-card px-4 py-3 mb-4 overflow-x-auto">
            <p className="text-[11px] text-muted-foreground mb-2">Gates, fixed before each first run</p>
            <table className="w-full text-[13px] tabular-nums min-w-[520px]">
              <thead>
                <tr className="text-[11px] text-muted-foreground text-left">
                  <th className="font-normal pb-2">Style</th>
                  <th className="font-normal pb-2 text-right" title="Monthly correlation with AQR's or French's published series">Correlation</th>
                  <th className="font-normal pb-2 text-right">Bar</th>
                  <th className="font-normal pb-2 text-right">Months</th>
                  <th className="font-normal pb-2 text-right" title="Our version, before costs">Sharpe</th>
                  <th className="font-normal pb-2 pl-3">Result</th>
                </tr>
              </thead>
              <tbody>
                {data.gates.map(g => (
                  <tr key={g.style} className="border-t border-border/60">
                    <td className="py-1.5 pr-3 font-semibold">{g.style}</td>
                    <td className="py-1.5 text-right">{g.corr.toFixed(2)}</td>
                    <td className="py-1.5 text-right text-muted-foreground">{g.threshold?.toFixed(1) ?? '—'}</td>
                    <td className="py-1.5 text-right text-muted-foreground">{g.months}</td>
                    <td className="py-1.5 text-right">{g.sharpe?.toFixed(2) ?? '—'}</td>
                    <td className={`py-1.5 pl-3 ${g.passed ? 'text-emerald-600 dark:text-emerald-400' : 'text-red-600 dark:text-red-400'}`}>
                      {g.passed ? 'Passed: in the book' : 'Missed: left out'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid gap-3 lg:grid-cols-3 mb-4">
            {Object.entries(data.styles).map(([name, s]) => <StyleCard key={name} name={name} s={s} />)}
          </div>

          <div className="grid gap-3 lg:grid-cols-[2fr_1fr] mb-4">
            <div className="news-card px-4 py-3">
              <p className="text-[15px] font-semibold">The combined book</p>
              <p className="text-[11px] text-muted-foreground mb-2">Growth of $1 over T-bills, {data.book.months.length} months</p>
              <TimeSeriesChart series={bookSeries} H={220} />
              <ChartLegend items={bookSeries.map(x => ({ label: x.label, cls: x.cls, dash: !!x.dash }))} />
              <div className="mt-3"><StatsTable stats={data.book.stats} /></div>
              <p className="text-[11px] text-muted-foreground mt-2 tabular-nums">
                Costs a year: trading {pct(data.book.costs_a_year.trading, 2)} at $100k
                ({pct(data.book.costs_a_year.trading_10m, 2)} at $10M), financing {pct(data.book.costs_a_year.financing, 2)}.
                Average scale {data.book.leverage.toFixed(2)}×.
              </p>
            </div>
            <div className="news-card px-4 py-3">
              <p className="text-[15px] font-semibold">Largest positions</p>
              <p className="text-[11px] text-muted-foreground mb-3">Per $1 of capital, all styles netted</p>
              <HBarList signed unit="%"
                items={data.live.top.map(p => ({ label: p.symbol, value: Math.round(p.position * 1000) / 10, href: `/lab?symbol=${encodeURIComponent(p.symbol)}` }))} />
            </div>
          </div>

          {data.record.results.length > 0 && (
            <div className="news-card px-4 py-3 mb-4 overflow-x-auto">
              <p className="text-[11px] text-muted-foreground mb-2">Forward record, month by month</p>
              <table className="w-full text-[13px] tabular-nums min-w-[480px]">
                <thead>
                  <tr className="text-[11px] text-muted-foreground text-left">
                    <th className="font-normal pb-2">Month</th>
                    <th className="font-normal pb-2 text-right">Before costs</th>
                    <th className="font-normal pb-2 text-right">After costs</th>
                    <th className="font-normal pb-2 text-right" title="How far today's data would move the recorded positions">Revised since</th>
                  </tr>
                </thead>
                <tbody>
                  {data.record.results.map(r => (
                    <tr key={r.month} className="border-t border-border/60">
                      <td className="py-1.5">{monthLabel(r.month)}</td>
                      <td className="py-1.5 text-right">{signedPct(r.gross_return, 2)}</td>
                      <td className="py-1.5 text-right">{signedPct(r.net_return, 2)}</td>
                      <td className="py-1.5 text-right text-muted-foreground">{pct(r.positions_moved_since, 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}

      <p className="text-xs text-muted-foreground mt-8 max-w-3xl leading-relaxed">
        Trend: Moskowitz, Ooi &amp; Pedersen (2012), on 16 ETFs. Momentum and value: Asness, Moskowitz &amp; Pedersen
        (2013), on S&amp;P 500 members by date; value uses today&apos;s price (Asness &amp; Frazzini 2013). Low beta
        (Frazzini &amp; Pedersen 2014) and quality (Asness, Frazzini &amp; Pedersen 2019) missed their gates and stay
        out. Costs: half the spread plus square-root impact; longs financed at the T-bill plus 1%, shorts pay 0.5%.
        Before 2016 the store misses many companies that left the index, which flatters or hurts the early years.
        Paper only: no real money. Not financial advice. <Link href="/odds" className="underline">Odds</Link>.
      </p>
    </div>
  )
}
