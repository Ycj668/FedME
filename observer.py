import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from scipy.interpolate import griddata
from collections import defaultdict
import config

plt.rcParams['font.family'] = ['DejaVu Serif']
plt.rcParams['axes.unicode_minus'] = False

class EmotionalDynamicsObserver:
    def __init__(self, num_subjects=15, num_classes=4):
        self.num_subjects = num_subjects
        self.num_classes = num_classes
        self.cache = {}
        self.global_centers = {}
        self.report = {}

    def load(self, sub_id, round_num=1, epoch=10):
        key = f"{sub_id}_{round_num}_{epoch}"
        if key in self.cache:
            return self.cache[key]
        path = os.path.join(config.tsne_features_dir,
            f"client{sub_id}_round{round_num}_epoch{epoch}_tsne.pkl")
        if not os.path.exists(path):
            return None
        with open(path, 'rb') as f:
            data = pickle.load(f)
        feats = data['features']
        labels = data['labels']
        self.cache[key] = (feats, labels)
        return feats, labels

    def analyze_all(self, round_num=1, epoch=10):
        for c in range(self.num_classes):
            feats_list = []
            for s in range(1, self.num_subjects+1):
                res = self.load(s, round_num, epoch)
                if res is None: continue
                f, lb = res
                mask = (lb == c)
                if np.any(mask):
                    feats_list.append(f[mask])
            if feats_list:
                all_c = np.concatenate(feats_list, axis=0)
                self.global_centers[c] = np.mean(all_c, axis=0)

        for s in range(1, self.num_subjects+1):
            res = self.load(s, round_num, epoch)
            if res is None: continue
            f, lb = res
            intensities = []
            stabilities = []
            valid = True

            for c in range(self.num_classes):
                mask = (lb == c)
                cf = f[mask]
                if len(cf) < 3:
                    valid = False
                    break
                mu = np.mean(cf, axis=0)
                var = np.var(cf, axis=0).mean()
                inten = np.linalg.norm(mu - self.global_centers[c])
                stab = 1.0 / (var + 1e-8)
                intensities.append(inten)
                stabilities.append(stab)

            if not valid:
                continue

            amp = np.max(intensities) - np.min(intensities)
            consis = np.mean(stabilities)
            self.report[s] = {
                "intensity": intensities,
                "stability": stabilities,
                "amplitude": amp,
                "consistency": consis
            }
        return self.report

    def plot_3d_heatmap(self):
        subs = sorted(self.report.keys())
        C = self.num_classes
        if not subs:
            return

        x_pts = []
        y_pts = []
        z_pts = []
        for s in subs:
            for c in range(C):
                x_pts.append(s)
                y_pts.append(c)
                z_pts.append(self.report[s]['intensity'][c])

        x_pts = np.array(x_pts)
        y_pts = np.array(y_pts)
        z_pts = np.array(z_pts)

        xi = np.linspace(min(subs), max(subs), 100)
        yi = np.linspace(0, C - 1, 100)
        XI, YI = np.meshgrid(xi, yi)
        ZI = griddata((x_pts, y_pts), z_pts, (XI, YI), method='cubic')

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')

        surf = ax.plot_surface(XI, YI, ZI,
                               cmap=cm.viridis,
                               linewidth=0,
                               antialiased=True,
                               shade=True,
                               alpha=0.9)

        ax.contour(XI, YI, ZI, zdir='z', offset=ZI.min(), cmap=cm.viridis, linestyles='solid', alpha=0.6)
        ax.set_xticks(subs)
        ax.set_yticks(range(C))
        ax.set_yticklabels(['Neutral', 'sad', 'fear', 'happy'], fontsize=12)
        ax.view_init(elev=25, azim=-60)
        ax.set_zticklabels([])

        ax_top = fig.add_axes([0.26, 0.64, 0.15, 0.15])
        im = ax_top.imshow(ZI, extent=[min(subs), max(subs), 0, C - 1],
                           origin='lower', cmap=cm.viridis, aspect='auto')
        ax_top.set_xticks(subs)
        ax_top.tick_params(axis='both', labelsize=7)
        ax_top.set_yticks(range(C))
        ax_top.set_yticklabels(['N', 'S', 'F', 'H'], fontsize=7)

        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=16, pad=0.015)
        plt.tight_layout()
        plt.show()

    def plot_full_radar(self):
        subs = sorted(self.report.keys())
        C = self.num_classes
        if not subs or C == 0:
            return

        angles = np.linspace(0, 2 * np.pi, C, endpoint=False).tolist()
        angles += angles[:1]
        mean_inten = np.zeros(C)
        count = 0
        for s in subs:
            mean_inten += np.array(self.report[s]['intensity'])
            count += 1
        mean_inten /= count
        mean_plot = mean_inten.tolist() + [mean_inten[0]]

        all_vals = []
        for s in subs:
            all_vals.extend(self.report[s]['intensity'])
        max_val = np.max(all_vals) * 1.25

        fig, ax = plt.subplots(figsize=(10, 8), subplot_kw={'polar': True})
        colors = plt.cm.tab20(np.linspace(0, 1, len(subs)))

        for idx, s in enumerate(subs):
            vals = self.report[s]['intensity']
            vals += vals[:1]
            ax.plot(angles, vals, color=colors[idx], linewidth=1, alpha=0.8, label=f'S{s}')

        ax.plot(angles, mean_plot, color='#d62728', linewidth=2, alpha=0.9, label='Mean')
        ax.fill(angles, mean_plot, color='#ff9896', alpha=0.25)

        top_n_map = {0: 2, 1: 3, 2: 2, 3: 2}
        for c in range(C):
            top_k = top_n_map[c]
            score_list = [(s, self.report[s]['intensity'][c]) for s in subs]
            score_list = sorted(score_list, key=lambda x: x[1], reverse=True)
            seen = set()
            top_list = []
            for s, v in score_list:
                if s not in seen:
                    seen.add(s)
                    top_list.append((s, v))
            top_list = top_list[:top_k]
            base_r = max_val * 0.85
            angle_c = angles[c]
            for i, (s, val) in enumerate(top_list):
                r = base_r + i * 0.12
                a = angle_c - 0.09 if i == 1 else (angle_c + 0.09 if i == 2 else angle_c)
                ax.text(a, r, f'S{s}', fontsize=12, fontweight='bold', color='crimson', ha='center', va='center',
                        bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='crimson', alpha=0.95))

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(['neutral', 'sad', 'fear', 'happy'], fontsize=16)
        ax.set_ylim(0, max_val)
        ax.grid(True, linestyle='--', alpha=0.7, linewidth=1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1), fontsize=13, ncol=2, handlelength=1, columnspacing=0.5)
        plt.tight_layout()
        plt.show()

    def print_report(self):
        print("\n" + "="*60)
        print("      Emotional Dynamics Observer Report")
        print("="*60)
        for s in sorted(self.report.keys()):
            r = self.report[s]
            print(f"Sub{s:2d} | Amplitude: {r['amplitude']:6.3f} | Consistency: {r['consistency']:6.3f}")
        print("="*60 + "\n")


if __name__ == "__main__":
    obs = EmotionalDynamicsObserver(num_subjects=15, num_classes=4)
    obs.analyze_all(round_num=1, epoch=10)
    obs.plot_3d_heatmap()
    obs.plot_full_radar()




