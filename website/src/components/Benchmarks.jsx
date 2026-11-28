import { Fragment } from 'react';
import { ArrowRight, Layers } from 'lucide-react';
import { BENCHMARKS } from '../data/benchmarks.js';
import { useI18n } from '../i18n/I18nContext.jsx';

export default function Benchmarks() {
  const { lang, t } = useI18n();

  const rows = BENCHMARKS.clean5Domain;
  const maxCer = Math.max(...rows.map((r) => r.greedyCer), 7);

  const sections = [
    { key: 'unseen', title: t('benchmarks.groupUnseen'), items: rows.filter((r) => r.group === 'unseen') },
    { key: 'heldout', title: t('benchmarks.groupHeldout'), items: rows.filter((r) => r.group === 'heldout') },
    { key: 'summary', title: null, items: rows.filter((r) => r.group === 'summary') },
  ];

  return (
    <section
      id="benchmarks"
      className="border-t border-slate-200/80 bg-white/60 py-16 sm:py-20 dark:border-slate-800/80 dark:bg-slate-900/40"
    >
      <div className="mx-auto max-w-6xl px-4 sm:px-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="max-w-2xl">
            <span className="font-mono text-xs font-semibold uppercase tracking-wider text-indigo-700 dark:text-indigo-400">
              {t('benchmarks.eyebrow')}
            </span>
            <h2 className="mt-2 text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl dark:text-white">
              {t('benchmarks.title')}
            </h2>
            <p className="mt-3 text-sm text-slate-600 sm:text-base dark:text-slate-300">
              {t('benchmarks.subtitle')}
            </p>
          </div>

          <span className="inline-flex items-center rounded-xl border border-slate-200 bg-white px-3.5 py-2 font-mono text-xs font-semibold text-slate-700 shadow-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200">
            {t('benchmarks.badgeCpu')}
          </span>
        </div>

        {/* Visual Benchmark Table + Bars */}
        <div className="mt-8 overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] text-left text-sm">
              <thead className="border-b border-slate-200 bg-slate-50/80 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:border-slate-800 dark:bg-slate-950/60 dark:text-slate-400">
                <tr>
                  <th className="px-5 py-3.5">{t('benchmarks.colSplit')}</th>
                  <th className="px-4 py-3.5 text-right">{t('benchmarks.colClips')}</th>
                  <th className="px-4 py-3.5">
                    {t('benchmarks.colGreedy')} vs. {t('benchmarks.colBeam5')}
                  </th>
                  <th className="px-4 py-3.5 text-right">{t('benchmarks.colExact')}</th>
                  <th className="px-5 py-3.5 text-right">{t('benchmarks.colLatency')}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                {sections.map((section) => (
                  <Fragment key={section.key}>
                    {section.title && (
                      <tr className="bg-slate-50/90 dark:bg-slate-800/60">
                        <td
                          colSpan={5}
                          className="px-5 py-2 font-mono text-[11px] font-bold uppercase tracking-wider text-slate-500 dark:text-slate-300"
                        >
                          {section.title}
                        </td>
                      </tr>
                    )}
                    {section.items.map((row) => {
                      const greedyPct = Math.max(4, (row.greedyCer / maxCer) * 100);
                      const beam5Pct = Math.max(4, (row.beam5Cer / maxCer) * 100);
                      return (
                        <tr
                          key={row.id}
                          className={
                            row.isSummary
                              ? 'bg-indigo-50/50 font-semibold dark:bg-indigo-950/50'
                              : 'hover:bg-slate-50/60 dark:hover:bg-slate-800/40'
                          }
                        >
                          <td className="px-5 py-4 text-slate-900 dark:text-slate-100">
                            <div className="flex flex-wrap items-center gap-2">
                              <span>{lang === 'km' ? row.labelKm : row.labelEn}</span>
                              {row.unseen && (
                                <span className="rounded-md bg-amber-50 px-2 py-0.5 text-[11px] font-semibold text-amber-800 dark:bg-amber-500/15 dark:text-amber-300">
                                  {t('benchmarks.unseenTag')}
                                </span>
                              )}
                              {row.isSummary && (
                                <span className="rounded-md bg-indigo-100 px-2 py-0.5 text-[11px] font-semibold text-indigo-800 dark:bg-indigo-500/20 dark:text-indigo-300">
                                  {t('benchmarks.summaryTag')}
                                </span>
                              )}
                            </div>
                          </td>
                          <td className="px-4 py-4 text-right font-mono text-xs text-slate-600 dark:text-slate-300">
                            {row.clips}
                          </td>
                          <td className="px-4 py-4">
                            <div className="flex flex-col gap-1.5">
                              <div className="flex items-center gap-2">
                                <div className="h-2 w-40 overflow-hidden rounded-full bg-slate-100 sm:w-52 dark:bg-slate-800">
                                  <div
                                    style={{ width: `${beam5Pct}%` }}
                                    className="h-full rounded-full bg-indigo-600 dark:bg-indigo-400"
                                  />
                                </div>
                                <span className="font-mono text-xs font-bold text-indigo-700 dark:text-indigo-300">
                                  {row.beam5Cer.toFixed(2)}%
                                </span>
                              </div>
                              <div className="flex items-center gap-2">
                                <div className="h-1.5 w-40 overflow-hidden rounded-full bg-slate-100 sm:w-52 dark:bg-slate-800">
                                  <div
                                    style={{ width: `${greedyPct}%` }}
                                    className="h-full rounded-full bg-slate-400 dark:bg-slate-500"
                                  />
                                </div>
                                <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                                  {row.greedyCer.toFixed(2)}% greedy
                                </span>
                              </div>
                            </div>
                          </td>
                          <td className="px-4 py-4 text-right font-mono text-xs text-slate-700 dark:text-slate-200">
                            {row.beam5Exact.toFixed(1)}%
                          </td>
                          <td className="px-5 py-4 text-right font-mono text-xs text-slate-600 dark:text-slate-300">
                            {row.beam5Latency}
                          </td>
                        </tr>
                      );
                    })}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
          <div className="border-t border-slate-100 bg-slate-50/60 px-5 py-3 text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-950/40 dark:text-slate-400">
            {t('benchmarks.note')}
          </div>
        </div>

        {/* Architecture Pipeline */}
        <div className="mt-10 rounded-2xl border border-slate-200 bg-white p-6 shadow-xs sm:p-7 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center gap-2 text-indigo-700 dark:text-indigo-400">
            <Layers className="h-4 w-4" />
            <h3 className="text-base font-bold text-slate-900 sm:text-lg dark:text-white">
              {t('benchmarks.archTitle')}
            </h3>
          </div>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
            {t('benchmarks.archSubtitle')}
          </p>

          <div className="mt-6 grid grid-cols-1 gap-3 md:grid-cols-5">
            {BENCHMARKS.architectureStages.map((stage, idx) => (
              <div key={stage.id} className="relative flex items-stretch">
                <div className="flex-1 rounded-xl border border-slate-200 bg-[#FAF9F6] p-4 dark:border-slate-800 dark:bg-[#0B1020]">
                  <div className="font-mono text-[11px] font-bold text-indigo-700 dark:text-indigo-400">
                    0{idx + 1}
                  </div>
                  <div className="mt-1 text-sm font-bold text-slate-900 dark:text-white">
                    {lang === 'km' ? stage.titleKm : stage.titleEn}
                  </div>
                  <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
                    {lang === 'km' ? stage.detailKm : stage.detailEn}
                  </p>
                </div>
                {idx < BENCHMARKS.architectureStages.length - 1 && (
                  <ArrowRight className="mx-1 hidden h-4 w-4 shrink-0 self-center text-slate-400 md:block dark:text-slate-600" />
                )}
              </div>
            ))}
          </div>

          <div className="mt-6 grid grid-cols-2 gap-3 border-t border-slate-100 pt-5 sm:grid-cols-4 dark:border-slate-800">
            {BENCHMARKS.modelSpecs.map((spec) => (
              <div key={spec.labelEn} className="rounded-xl bg-slate-50 p-3.5 dark:bg-slate-800/60">
                <div className="text-xs text-slate-500 dark:text-slate-400">
                  {lang === 'km' ? spec.labelKm : spec.labelEn}
                </div>
                <div className="mt-1 font-mono text-sm font-bold text-slate-900 dark:text-white">
                  {spec.value}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
