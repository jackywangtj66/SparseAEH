"""Compare fitted mixture responsibilities, not calibrated biological uncertainty."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import rel_entr, xlogy


def _probabilities(values):
    values = np.array(values, dtype=float, copy=True)
    if (values.ndim != 2 or values.shape[0] == 0 or values.shape[1] < 2
            or not np.isfinite(values).all() or np.any(values < 0)
            or np.any(values > 1 + 1e-6)):
        raise ValueError('Expected a finite nonnegative gene-by-component probability matrix, K >= 2.')
    totals = values.sum(axis=1)
    if not np.allclose(totals, 1, rtol=0, atol=1e-6):
        raise ValueError('Responsibility rows must sum to one (within 1e-6).')
    # Correct only accepted floating-point drift; never alter the original fit.
    values /= totals[:, None]
    return values


def compare_responsibilities(sparse, full, genes, confidence_threshold=0.95):
    sparse, full = _probabilities(sparse), _probabilities(full)
    genes = pd.Index(genes)
    if sparse.shape != full.shape or len(genes) != sparse.shape[0]:
        raise ValueError('Both matrices must have the same gene order, gene count and component count.')
    if not genes.is_unique or genes.isna().any():
        raise ValueError('Gene identifiers must be unique and nonmissing.')
    if not np.isfinite(confidence_threshold) or not 0 < confidence_threshold <= 1:
        raise ValueError('confidence_threshold must lie in (0, 1].')

    n, k = sparse.shape
    sparse_labels, full_labels = sparse.argmax(axis=1), full.argmax(axis=1)
    overlap = np.zeros((k, k), dtype=int)
    np.add.at(overlap, (sparse_labels, full_labels), 1)
    rows, cols = linear_sum_assignment(-overlap)
    permutation = np.empty(k, dtype=int)
    permutation[rows] = cols
    # Report ambiguous hard-label matching rather than selecting by probability similarity.
    optimum = overlap[rows, cols].sum()
    unique = True
    for row, col in zip(rows, cols):
        alternative = overlap.copy()
        alternative[row, col] = -n - 1
        a, b = linear_sum_assignment(-alternative)
        if alternative[a, b].sum() == optimum:
            unique = False
            break
    full_aligned = full[:, permutation]
    inverse = np.argsort(permutation)
    full_labels_aligned = inverse[full_labels]
    agree = sparse_labels == full_labels_aligned
    midpoint = (sparse + full_aligned) / 2
    jsd = (rel_entr(sparse, midpoint).sum(axis=1)
           + rel_entr(full_aligned, midpoint).sum(axis=1)) / (2 * np.log(2))
    jsd = np.clip(jsd, 0, 1)
    sparse_entropy = np.clip(-xlogy(sparse, sparse).sum(axis=1) / np.log(k), 0, 1)
    full_entropy = np.clip(-xlogy(full_aligned, full_aligned).sum(axis=1) / np.log(k), 0, 1)
    sparse_max, full_max = sparse.max(axis=1), full_aligned.max(axis=1)
    details = pd.DataFrame({
        'gene': genes, 'sparse_cluster': sparse_labels,
        'full_cluster_original': full_labels, 'full_cluster_aligned': full_labels_aligned,
        'hard_assignment_agrees': agree,
        'sparse_max_responsibility': sparse_max, 'full_max_responsibility': full_max,
        'max_responsibility_difference_sparse_minus_full': sparse_max - full_max,
        'sparse_normalized_entropy': sparse_entropy, 'full_normalized_entropy': full_entropy,
        'entropy_difference_sparse_minus_full': sparse_entropy - full_entropy,
        'js_divergence_bits': jsd,
        'total_variation': np.abs(sparse - full_aligned).sum(axis=1) / 2,
    })
    summaries = []
    for name, mask in [('all', np.ones(n, dtype=bool)), ('same_assignment', agree),
                       ('different_assignment', ~agree)]:
        row = {'subset': name, 'genes': int(mask.sum())}
        if mask.any():
            row.update(
                assignment_agreement=float(agree[mask].mean()),
                js_divergence_mean=float(jsd[mask].mean()),
                js_divergence_median=float(np.median(jsd[mask])),
                js_divergence_p95=float(np.quantile(jsd[mask], .95)),
                js_divergence_max=float(jsd[mask].max()),
                total_variation_mean=float(details.loc[mask, 'total_variation'].mean()),
                max_responsibility_mean_absolute_difference=float(np.abs(sparse_max[mask] - full_max[mask]).mean()),
                entropy_mean_absolute_difference=float(np.abs(sparse_entropy[mask] - full_entropy[mask]).mean()),
                both_near_one_fraction=float(((sparse_max[mask] >= 1 - 1e-12)
                                              & (full_max[mask] >= 1 - 1e-12)).mean()),
            )
            for method, confidence, entropy in [('sparse', sparse_max, sparse_entropy),
                                                ('full', full_max, full_entropy)]:
                row[method + '_mean_max_responsibility'] = float(confidence[mask].mean())
                row[method + '_mean_normalized_entropy'] = float(entropy[mask].mean())
                row[method + '_confident_fraction'] = float((confidence[mask] >= confidence_threshold).mean())
        summaries.append(row)
    alignment = pd.DataFrame({'sparse_component': np.arange(k),
                              'full_component': permutation,
                              'overlapping_hard_assignments': overlap[np.arange(k), permutation]})
    return dict(summary=pd.DataFrame(summaries), per_gene=details, alignment=alignment,
                sparse=sparse, full_aligned=full_aligned,
                metadata={
                    'genes': n, 'components': k, 'component_indices': 'zero-based',
                    'matching': 'Hungarian maximum hard-assignment overlap; probabilities not used to choose matching',
                    'matching_unique': unique, 'confidence_threshold': confidence_threshold,
                    'js_divergence': '0.5 * KL2(p || (p+q)/2) + 0.5 * KL2(q || (p+q)/2); range [0,1]; not its square root',
                    'normalized_entropy': '-sum(p*ln(p))/ln(K); 0*ln(0)=0; range [0,1]',
                    'near_one_threshold': 1 - 1e-12,
                    'probability_handling': 'Row sums validated within 1e-6, then normalized for floating-point drift; zeros retained.',
                    'interpretation': 'Final-fit agreement, not biological accuracy or uncertainty calibration; combines approximation and fitting effects.',
                })


def plot_responsibility_comparison(details):
    import matplotlib.pyplot as plt
    style = {'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False,
             'axes.spines.right': False, 'axes.edgecolor': '#495259', 'text.color': '#20282c'}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.8))
        fig.subplots_adjust(left=.09, right=.98, bottom=.23, top=.84, wspace=.34)
        for ax, letter, title, suffix in zip(
                axes, ['A', 'B'], ['Maximum responsibility', 'Normalized entropy'],
                ['max_responsibility', 'normalized_entropy']):
            ax.plot([0, 1], [0, 1], '--', color='#777777', lw=.9, zorder=0)
            for agreed, color, marker, label in [
                    (True, '#245887', 'o', 'Same assignment'),
                    (False, '#ad501c', 'x', 'Different assignment')]:
                group = details.loc[details.hard_assignment_agrees == agreed]
                ax.scatter(group['full_' + suffix], group['sparse_' + suffix],
                           color=color, marker=marker, s=24, alpha=.75, linewidths=.8,
                           label=f'{label} (n={len(group)})', rasterized=True)
            ax.set(xlim=(-.025, 1.025), ylim=(-.025, 1.025),
                   xlabel='Full-covariance GEM', ylabel='SparseAEH',
                   xticks=[0, .25, .5, .75, 1], yticks=[0, .25, .5, .75, 1])
            ax.set_aspect('equal')
            ax.text(-.15, 1.08, letter, transform=ax.transAxes, weight='bold', fontsize=13)
            ax.set_title(title, fontsize=11, pad=12)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .025),
                   frameon=False, ncol=2)
    return fig


def record_responsibility_comparison(output, sparse, full, genes, *, confidence_threshold=.95,
                                     provenance=None):
    """Write comparison tables and figure; the caller displays/closes the figure."""
    result = compare_responsibilities(sparse, full, genes, confidence_threshold)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for key in ('summary', 'per_gene', 'alignment'):
        result[key].to_csv(output / (key + '.csv'), index=False)
    columns = ['component_' + str(i) for i in range(result['sparse'].shape[1])]
    for key in ('sparse', 'full_aligned'):
        pd.DataFrame(result[key], index=pd.Index(genes, name='gene'), columns=columns).to_csv(
            output / (key + '_responsibilities.csv'))
    metadata = dict(result['metadata'], provenance=provenance or {})
    (output / 'settings.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    fig = plot_responsibility_comparison(result['per_gene'])
    for suffix in ('png', 'pdf'):
        fig.savefig(output / ('responsibility_comparison.' + suffix), dpi=300, facecolor='white')
    result['figure'] = fig
    return result
