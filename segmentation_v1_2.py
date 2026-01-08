# Tirsak" (Elbow) metodi yordamida delta uchun optimal qiymatni topadi.
#  23.09.2025

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

from scipy.spatial.distance import pdist, squareform
import heapq
from kneed import KneeLocator


class YadroSegmentation:
	"""
	Tasvir klasterlash (segmentatsiya) jarayonini yakka klass ichida
	OOP tamoyillariga asoslangan holda amalga oshiruvchi klass.
	"""

	def __init__(self, data, epsilon=0.8):
		"""
		:param data: Masalan, 2D masofalar uchun (N x 2) o'lchamdagi numpy array
		:param epsilon: Chek vazni (threshold) grafiga qirra qo'shishda ishlatiladi
		"""
		self.data = data
		self.epsilon = epsilon
		self.G = None            # Yaratiladigan graf
		self.Dt_sequence = None  # Zichlik o'zgarishlar ketma-ketligi
		self.Mt_sequence = None  # Eng zaif tugunlar ketma-ketligi
		self.labels_ = None  # To store the cluster labels after fitting
		self.lcp = None
		self.core_segments = None  # To store core segments
		self.segments_ = None
		
        # Store the actually used parameters for traceability
		self.used_delta = None
		self.used_beta = None

	def create_graph_with_weights(self):
		"""
		data da berilgan nuqtalar orasidagi evklid masofa asosida graph yaratish
		va (max_distance - distance)/max_distance formulasiga o'xshash tarzda vazn berish.
		"""
		self.G = nx.Graph()
		
		# Masofalarni hisoblaymiz
		distance_matrix = pdist(self.data, metric='euclidean')
		A = squareform(distance_matrix)
		
		# Max har bir qator bo'yicha (har bir nuqta bo'yicha)
		max_vals = np.max(A, axis=1, keepdims=True)
		weight_matrix = (max_vals - A) / max_vals
		
		# Qirralarni qo‘shish (vektorlashtirilgan usul)
		# Bu usul katta ma'lumotlar to'plami uchun ancha tezroq ishlaydi.
		rows, cols = np.where(np.triu(weight_matrix, k=1) > self.epsilon)
		edges = zip(rows, cols, weight_matrix[rows, cols])
		self.G.add_weighted_edges_from(edges)

	def find_max_min_neighbors(self):
		"""
		Grafiga asoslangan holda maksimal va minimal darajali tugunlarni topish.
		Izolyatsiyalangan tugunlar ro‘yxatini ham qaytaradi.
		"""
		if self.G is None:
			raise ValueError("Graf hali yaratilmagan. create_graph_with_weights() chaqiring.")

		degrees = dict(self.G.degree())
		max_degree_node = max(degrees, key=degrees.get)
		min_degree_node = min(degrees, key=degrees.get)
		max_degree = degrees[max_degree_node]
		min_degree = degrees[min_degree_node]

		isolated_nodes = [node for node, deg in self.G.degree() if deg == 0]

		return max_degree_node, max_degree, min_degree_node, min_degree, isolated_nodes

	def compute_local_density(self, G):
		"""
		Tugunlarning qo‘shnilari bilan qirra vaznlarini yig‘indi sifatida
		lokal zichlik (density) qiymatini qaytaradi.
		"""
		density = {}
		for node in G.nodes:
			density[node] = sum(G[node][nbr]['weight'] for nbr in G.neighbors(node))
		return density

	def compute_density_variation_sequence(self):
		"""
		Zichlik o'zgarishlar ketma-ketligini (Dt_sequence) va eng zaif tugunlar ketma-ketligini (Mt_sequence) heapq
		yordamida samarali hisoblaydi. Bu implementatsiya har bir qadamda heapni qayta qurishdan saqlanadi,
		bu esa katta graflar uchun ishlash tezligini sezilarli darajada oshiradi.
		"""
		if self.G is None:
			raise ValueError("Graf hali yaratilmagan. create_graph_with_weights() chaqiring.")

		# Lokal zichliklarni boshlang‘ich hisoblash
		density = self.compute_local_density(self.G)
		# Heap (min-heap) zichlik va tugun juftliklaridan iborat
		heap = [(density[node], node) for node in self.G.nodes()]
		heapq.heapify(heap)

		# Qaysi tugunlar allaqachon ketma-ketlikka qo'shilganini kuzatish
		processed_nodes = set()

		Dt_sequence = []
		Mt_sequence = []

		while heap:
			# Heapdan eng kichik zichlikka ega tugunni olamiz
			Dt, Mt = heapq.heappop(heap)

			# Agar bu tugun allaqachon qayta ishlangan bo'lsa (heapdagi eski yozuv), o'tkazib yuboramiz
			if Mt in processed_nodes:
				continue

			# Tugunni qayta ishlangan deb belgilaymiz va ketma-ketliklarga qo'shamiz
			processed_nodes.add(Mt)
			Dt_sequence.append(Dt)
			Mt_sequence.append(Mt)

			# Qo‘shnilar zichligini yangilash
			for nbr in self.G.neighbors(Mt):
				# Faqat hali qayta ishlanmagan qo'shnilarni yangilaymiz
				if nbr not in processed_nodes:
					density[nbr] -= self.G[Mt][nbr]['weight']
					# Yangilangan zichlik bilan qo'shnini heapga qayta qo'shamiz
					heapq.heappush(heap, (density[nbr], nbr))

		self.Dt_sequence = Dt_sequence
		self.Mt_sequence = Mt_sequence

		return Dt_sequence, Mt_sequence

	def identify_core_pixels(self, Dt_sequence, Mt_sequence, delta, beta):
		"""
		Zichlik pasayish tezligi R_t ga asoslangan holda asosiy (core) tugunlarni aniqlash.
		:param Dt_sequence: Zichliklar ketma-ketligi
		:param Mt_sequence: Eng zaif tugunlar ketma-ketligi
		:param delta: R_t ni saralashdagi nisbiy threshold (masalan, 0.5)
		:param beta: Ketma-ket R_t > alpha bo'lgan minimal son (masalan, 5)
		:return: core_pixels ro‘yxati
		"""
		# R_t = (D_t - D_(t+1)) / D_t
		Rt_sequence = []
		for t in range(len(Dt_sequence) - 1):
			if Dt_sequence[t] != 0:
				Rt_sequence.append((Dt_sequence[t] - Dt_sequence[t + 1]) / Dt_sequence[t])
			else:
				Rt_sequence.append(0)

		# Ijobiy R_t larni saralab, sorted qilamiz
		positive_Rt = [r for r in Rt_sequence if r > 0]
		if not positive_Rt:
			return []

		positive_Rt_sorted = sorted(positive_Rt)
		alpha_index = int(len(positive_Rt_sorted) * delta)
		if alpha_index >= len(positive_Rt_sorted):
			alpha_index = len(positive_Rt_sorted) - 1

		alpha = positive_Rt_sorted[alpha_index]
		print(f"Alpha (delta={delta} ga asoslangan): {alpha:.4f}")

		# Asosiy piksellar to'plamini aniqlash
		core_pixels = []
		consecutive_count = 0

		for t in range(len(Rt_sequence)):
			if Rt_sequence[t] > alpha:
				consecutive_count += 1
				if consecutive_count >= beta:
					core_pixels.append(Mt_sequence[t])
			else:
				consecutive_count = 0

		return core_pixels

	def partition_core_pixels(self, G, core_pixels, theta=0.1):
		"""
		Asosiy tugunlardan subgraf (core_graph) tuzib, past vaznli qirralar (w < theta) ni olib tashlaydi
		va ulanmagan komponentlarni topadi.
		"""
		core_graph = G.subgraph(core_pixels).copy()
		# Zaif qirralarni olib tashlash
		weak_edges = [(u, v) for u, v, w in core_graph.edges(data='weight') if w < theta]
		core_graph.remove_edges_from(weak_edges)

		# Ulanmagan komponentlarni (connected components) topish
		segments = list(nx.connected_components(core_graph))
		return segments

	def calculate_similarity(self, G, pixel, segment):
		"""
		Berilgan tugun (pixel) va segment orasidagi o‘rtacha vazn (similarity) ni hisoblash.
		"""
		weights = [G[pixel][s]['weight'] for s in segment if G.has_edge(pixel, s)]
		if weights:
			return np.mean(weights)
		return 0

	def expand_segments(self, G, Mt_sequence, core_segments, lambda_value=0.5):
		"""
		Orqaga ketma-ketlikda (Mt_sequence) tugunlarni klasterlarga qo‘shish (segmentlarni kengaytirish).
		:return: (segments, low_confidence_pixels)
		"""
		segments = [list(s) for s in core_segments if s] # Faqat bo'sh bo'lmagan segmentlarni olamiz
		low_confidence_pixels = set()
		# Asosiy (core) piksellarni boshidanoq qo'shilgan deb hisoblaymiz
		added_pixels = {node for seg in segments for node in seg}

		n = len(Mt_sequence)
		# Orqadan oldinga qarab (t = n-1 -> 0)
		for t in range(n - 1, -1, -1):
			Mt = Mt_sequence[t]

			if Mt not in added_pixels:
				# Har bir segment bilan o‘xshashlikni o‘lchaymiz
				similarities = []
				for i, seg in enumerate(segments):
					sim_val = self.calculate_similarity(G, Mt, seg)
					if sim_val > 0:
						similarities.append((i, sim_val))

				if similarities:
					similarities.sort(key=lambda x: x[1], reverse=True)
					s1, m1 = similarities[0]
					m2 = 0
					if len(similarities) > 1:
						m2 = similarities[1][1]

					# Eng o‘xshash segmentga qo‘shish
					if m1 > 0:
						segments[s1].append(Mt)
						added_pixels.add(Mt)
						if m2 > lambda_value * m1:
							low_confidence_pixels.add(Mt)
				else:
					# Hech bir segmentga mos kelmasa – yangi segment yaratamiz
					segments.append([Mt])
					added_pixels.add(Mt)

		# Yuqoridagi mantiq bo'yicha har bir tugun faqat bir marta qo'shiladi,
		# shuning uchun `set()` orqali takrorlanishlarni olib tashlashga hojat yo'q.

		# Shuningdek, `Mt_sequence` grafiga tegishli barcha tugunlarni o'z ichiga oladi va
		# har bir tugun qayta ishlanganligi sababli, `missing_nodes` ro'yxati bo'sh bo'lishi kerak.
		# Quyidagi kod bloki ehtiyot choralari sifatida qoldirilgan, ammo odatda ishlamasligi kerak.
		# all_nodes = set(G.nodes)
		# added_nodes = {node for seg in segments for node in seg}
		# missing_nodes = all_nodes - added_nodes
		# if missing_nodes:
		# 	# Bu holat yuzaga kelmasligi kerak. Agar kelsa, bu logik xato.
		# 	segments.extend([[node] for node in missing_nodes])
		return segments, low_confidence_pixels

	def compute_DVI(self, G, clusters):
		"""
		Klasterlar uchun 3 xil DVI qiymatlarini (DVI1, DVI2, DVI3) hisoblash.
		"""
		node_to_cluster = {}
		for i, cluster in enumerate(clusters):
			for node in cluster:
				node_to_cluster[node] = i

		intra_density = {node: 0 for node in G.nodes()}
		inter_density = {node: 0 for node in G.nodes()}

		for u, v, data in G.edges(data=True):
			w = data.get('weight', 1)
			if node_to_cluster[u] == node_to_cluster[v]:
				intra_density[u] += w
				intra_density[v] += w
			else:
				inter_density[u] += w
				inter_density[v] += w

		# DVI1
		dvi1_value = sum(intra_density.values()) - sum(inter_density.values())

		# DVI2 = Inter / Intra
		intra_sum = sum(intra_density.values())
		inter_sum = sum(inter_density.values())
		if intra_sum == 0:
			dvi2_value = float('inf')
		else:
			dvi2_value = inter_sum / intra_sum

		# DVI3
		dvi3_value = 0
		for node in G.nodes():
			if intra_density[node] > 0:
				dvi3_value += (inter_density[node] / intra_density[node])

		return dvi1_value, dvi2_value, dvi3_value

	def visualize_clusters(self, segments, show=True):
		"""
		Klasterlash natijalarini 2D ko‘rinishda tasvirlab berish.
		self.data[x] = 2D koordinata
		segments - klaster bo‘lib ajratilgan tugun ro‘yxatlari
		"""
		# Pozitsiya (nuqta) ni data dagi koordinatalarga tayansak bo'ladi
		pos = {i: self.data[i] for i in range(len(self.data))}
		color_list = ['r', 'g', 'b', 'y', 'c', 'm']  # ixtiyoriy ranglar ro‘yxati

		for idx, cluster in enumerate(segments):
			nx.draw_networkx_nodes(
				self.G, pos,
				nodelist=cluster,
				node_color=color_list[idx % len(color_list)],
				node_size=25
			)
		nx.draw_networkx_edges(self.G, pos, alpha=0.25)

		if show:
			plt.show()

	def find_optimal_params_elbow(self, beta=5, visualize_elbow=True):
		"""
		YANGILANGAN: "Tirsak" (Elbow) metodi yordamida delta uchun optimal qiymatni topadi.
		Bu versiya "chiziqdan eng uzoq nuqta" yondashuvidan foydalanadi, bu esa barqarorroq.

		:param beta: Beta uchun fiksatsiyalangan qiymat.
		:param visualize_elbow: Tirsakni topish jarayonini vizualizatsiya qilish uchun bayroq.
		:return: (optimal_delta, beta)
		"""
		print("Optimal delta'ni 'chiziqdan eng uzoq nuqta' metodi yordamida izlash...")
		if self.Dt_sequence is None or self.Mt_sequence is None:
			self.create_graph_with_weights()
			self.compute_density_variation_sequence()

		dt_seq = np.array(self.Dt_sequence)
		with np.errstate(divide='ignore', invalid='ignore'):
			Rt_sequence = (dt_seq[:-1] - dt_seq[1:]) / dt_seq[:-1]
		Rt_sequence[~np.isfinite(Rt_sequence)] = 0
		
		positive_Rt = sorted([r for r in Rt_sequence if r > 0])
		
		if len(positive_Rt) < 3:
			print("Tirsakni aniqlash uchun yetarli R_t qiymatlari topilmadi. Standart delta=0.5 qaytarilmoqda.")
			return 0.5, beta

		# --- Yangi mantiq: Chiziqdan eng uzoq nuqtani topish ---
		y_points = np.array(positive_Rt)
		x_points = np.arange(len(y_points))
		
		# Boshlang'ich va oxirgi nuqtalarni bog'laydigan chiziq
		p1 = np.array([x_points[0], y_points[0]])
		p2 = np.array([x_points[-1], y_points[-1]])

		# Har bir nuqtadan chiziqqacha bo'lgan perpendikulyar masofani hisoblash
		line_vec = p2 - p1
		line_vec_norm = np.linalg.norm(line_vec)
		if line_vec_norm == 0:
			print("Barcha R_t qiymatlari bir xil. Standart delta=0.5 qaytarilmoqda.")
			return 0.5, beta
			
		vec_from_p1 = np.array([x_points, y_points]).T - p1
		cross_product = np.cross(vec_from_p1, line_vec)
		distances = np.abs(cross_product) / line_vec_norm

		# Eng uzoq nuqtani (tirsakni) topish
		opt_idx = np.argmax(distances)
		optimal_delta = opt_idx / len(positive_Rt)
		
		# Natijani [0.05, 0.95] oralig'ida cheklaymiz
		optimal_delta = max(0.05, min(0.95, optimal_delta))
		print(f"Topilgan 'tirsak' nuqtasi (indeks {opt_idx}) asosida hisoblangan delta: {optimal_delta:.4f}")

		if visualize_elbow:
			plt.figure(figsize=(10, 6))
			plt.plot(x_points, y_points, 'b-', marker='.', label='Saralangan R_t qiymatlari')
			plt.plot([p1[0], p2[0]], [p1[1], p2[1]], 'r--', label='Boshlang\'ich-oxirgi nuqta chizig\'i')
			plt.plot(x_points[opt_idx], y_points[opt_idx], 'go', markersize=10, label=f'Topilgan Tirsak (Delta ≈ {optimal_delta:.2f})')
			plt.title("'Tirsak' Metodi Vizualizatsiyasi")
			plt.xlabel("Saralangan R_t Indeksi")
			plt.ylabel("R_t Qiymati")
			plt.legend()
			plt.grid(True)
			plt.show()

		return optimal_delta, beta
	
	
	def compute_CSI(self, G, core_segments):
		"""(TUZATILGAN) CSI (Core Separation Index) ni hisoblaydi."""
		if not core_segments or len(core_segments) < 2:
			return 0.0

		csi_ratios = []
		for i in range(len(core_segments)):
			core_i = set(core_segments[i])
			subgraph_i = G.subgraph(core_i)
			
			# TUZATILGAN: Zichlikni node soniga nisbatan hisoblash
			num_nodes_i = len(core_i)
			max_possible_edges = num_nodes_i * (num_nodes_i - 1) / 2
			if max_possible_edges > 0:
				cohesion_i = subgraph_i.size(weight='weight') / max_possible_edges
			else:
				cohesion_i = 0

			max_coupling = 0  # TUZATILGAN: 0 dan boshlash

			for j in range(len(core_segments)):
				if i == j:
					continue
				core_j = set(core_segments[j])
				
				# TUZATILGAN: Ikkala yo'nalishni hisobga olish
				boundary_weight = 0
				for u in core_i:
					for v in G.neighbors(u):
						if v in core_j:
							boundary_weight += G[u][v]['weight']

				num_possible = len(core_i) * len(core_j)
				coupling_ij = boundary_weight / num_possible if num_possible > 0 else 0
				max_coupling = max(max_coupling, coupling_ij)

			# TUZATILGAN: max_coupling = 0 bo'lganda to'g'ri ishlov berish
			if max_coupling > 0:
				csi_ratios.append(cohesion_i / max_coupling)
			elif cohesion_i > 0:
				csi_ratios.append(float('inf'))  # Ajratilgan, bog'liq emas
			else:
				csi_ratios.append(0.0)

		# Inf qiymatlarni olib tashlash
		finite_ratios = [r for r in csi_ratios if np.isfinite(r)]
		return np.mean(finite_ratios) if finite_ratios else 0.0
	
	
	def full_pipeline(self, delta=0.5, beta=5, theta=0.1, lambda_value=0.5,  visualize=True, use_elbow=False,visualize_elbow=True):
		"""
		Barcha bosqichlarni (graf yaratish, zichlikni hisoblash, asosiy piksellar,
		segmentlash, DVI) ketma-ket bajaruvchi qulay metod.
		"""
		# Agar qo'llanilsa, delta va beta ni 'tirsak' orqali tanlaymiz
		if use_elbow:
			# Graf va Dt/Mt ichida hisoblanadi (agar kerak bo'lsa)
			delta, beta = self.find_optimal_params_elbow(beta=beta,visualize_elbow=visualize_elbow)
			print(f"Topilgan optimal delta: {delta:.4f}, beta: {beta}")

		# 1. Graf yaratish
		self.create_graph_with_weights()

		# 2. Zichlik o‘zgarishlar ketma-ketligi
		if self.Dt_sequence is None or self.Mt_sequence is None:
			self.compute_density_variation_sequence()

		# 3. Asosiy piksellar (core) ni aniqlash
		core_pixels = self.identify_core_pixels(
			self.Dt_sequence,
			self.Mt_sequence,
			delta=delta,
			beta=beta
		)

		# 4. Core pixellar asosida bo‘linishni aniqlash
		core_segments = self.partition_core_pixels(self.G, core_pixels, theta=theta)
		print(f"Asosiy piksellar soni: {len(core_pixels)}")
		
	
		# 5. Segmentlarni kengaytirish
		segments, low_confidence_pixels = self.expand_segments(
			self.G,
			self.Mt_sequence,
			core_segments,
			lambda_value=lambda_value
		)

		# 6. DVI hisoblash
		dvi1, dvi2, dvi3 = self.compute_DVI(self.G, segments)
		
		# 6.1. (YANGI) CSI hisoblash
		csi_score = self.compute_CSI(self.G, core_segments)

		# 7. Vizual ko‘rinish
		if visualize:
			print(f"Klasterning umumiy soni: {len(segments)}")
			print(f"DVI1 = {dvi1}, DVI2 = {dvi2}, DVI3 = {dvi3}")
			print(f"CSI (Core Separation Index) = {csi_score:.4f}")
			self.visualize_clusters(segments, show=True)

		# To'liq uzunlikdagi (original namuna soni) label vektorini yaratish
		n_samples = len(self.data)
		classified_array = np.full(n_samples, -1)  # Barcha qiymatlarni -1 bilan boshlash
		for class_label, indices in enumerate(segments):
			classified_array[indices] = class_label

		self.labels_ = classified_array
		self.lcp = low_confidence_pixels
		self.core_segments = core_segments
		self.segments_ = segments  # To store final segments
		# store used params
		self.used_delta = delta
		self.used_beta = beta
		return self, dvi1, dvi2, dvi3
        
	def compute_silhouette(self, X, labels):
		"""Silhouette Coefficient ni hisoblash."""
		from sklearn.metrics import silhouette_score
		try:
			# -1 (noise) labellarni olib tashlash
			mask = labels != -1
			if np.sum(mask) < 2 or len(np.unique(labels[mask])) < 2:
				return -1.0
			return silhouette_score(X[mask], labels[mask])
		except:
			return -1.0

	def compute_dunn_index(self, X, labels):
		"""Dunn Index ni hisoblash."""
		try:
			# -1 (noise) labellarni olib tashlash
			mask = labels != -1
			X_clean = X[mask]
			labels_clean = labels[mask]

			unique_labels = np.unique(labels_clean)
			if len(unique_labels) < 2:
				return 0.0

			# Intra-cluster maksimal masofani hisoblash
			max_intra = 0
			for label in unique_labels:
				cluster_points = X_clean[labels_clean == label]
				if len(cluster_points) > 1:
					dists = pdist(cluster_points)
					max_intra = max(max_intra, np.max(dists))

			if max_intra == 0:
				return 0.0

			# Inter-cluster minimal masofani hisoblash
			min_inter = float('inf')
			for i, label1 in enumerate(unique_labels):
				for label2 in unique_labels[i+1:]:
					cluster1 = X_clean[labels_clean == label1]
					cluster2 = X_clean[labels_clean == label2]

					# Har ikkala klaster o'rtasidagi minimal masofani topish
					for p1 in cluster1:
						for p2 in cluster2:
							dist = np.linalg.norm(p1 - p2)
							min_inter = min(min_inter, dist)

			# Dunn Index = min_inter / max_intra
			return min_inter / max_intra if max_intra > 0 else 0.0
		except:
			return 0.0

	def find_optimal_delta(self, delta_range=np.linspace(0.1, 0.9, 10), beta=5, metric='csi'):
		"""(YANGI) Eng yaxshi delta'ni tanlangan metrika ('csi', 'dvi1', 'dvi2', 'dvi3', 'silhouette', 'dunn') bo'yicha topadi."""
		if not self.G: self.create_graph_with_weights()
		if not self.Dt_sequence: self.compute_density_variation_sequence()

		best_delta, best_score = None, -float('inf')
		print(f"Optimal delta '{metric}' metrikasi bo'yicha qidirilmoqda...")

		for delta in delta_range:
			core_pixels = self.identify_core_pixels(self.Dt_sequence, self.Mt_sequence, delta, beta)
			core_segments = self.partition_core_pixels(self.G, core_pixels, theta=0.1)

			score = -float('inf')
			if metric == 'csi':
				score = self.compute_CSI(self.G, core_segments)
			elif metric == 'silhouette':
				segments, _ = self.expand_segments(self.G, self.Mt_sequence, core_segments)
				n_samples = len(self.data)
				labels = np.full(n_samples, -1)
				for class_label, indices in enumerate(segments):
					labels[indices] = class_label
				score = self.compute_silhouette(self.data, labels)
			elif metric == 'dunn':
				segments, _ = self.expand_segments(self.G, self.Mt_sequence, core_segments)
				n_samples = len(self.data)
				labels = np.full(n_samples, -1)
				for class_label, indices in enumerate(segments):
					labels[indices] = class_label
				score = self.compute_dunn_index(self.data, labels)
			else:
				segments, _ = self.expand_segments(self.G, self.Mt_sequence, core_segments)
				dvi1, dvi2, dvi3 = self.compute_DVI(self.G, segments)
				if metric == 'dvi1': score = dvi1
				elif metric == 'dvi2': score = -dvi2
				elif metric == 'dvi3': score = -dvi3

			print(f"  delta={delta:.2f}, yadro_soni={len(core_segments)}, skor={score:.4f}")
			if score > best_score:
				best_score, best_delta = score, delta

		print(f"\nEng yaxshi delta topildi: {best_delta:.2f} (skor: {best_score:.4f})")
		return best_delta, best_score