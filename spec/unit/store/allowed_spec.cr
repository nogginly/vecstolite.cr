require "../../spec_helper"

Spectator.describe "Vecstolite::Store search with allowed" do
  alias Store = Vecstolite::Store(JSON::Any, JSON::Any)

  let(dims) { 32 }
  let(embedder) { Vecstolite::LexicalEmbedder.new(dimensions: dims) }

  private def unit(rng : Random, dims : Int32) : Vecstolite::Embedding
    values = Array(Float32).new(dims) { rng.rand(-1.0..1.0).to_f32 }
    norm = Math.sqrt(values.sum { |v| v * v }).to_f32
    Vecstolite::Embedding.new(dims) { |i| values[i] / norm }
  end

  # A unit vector near *centre*. Small *spread* means tight clusters.
  private def near(rng : Random, centre : Array(Float32), spread : Float64) : Vecstolite::Embedding
    values = centre.map { |c| (c + rng.rand(-spread..spread)).to_f32 }
    norm = Math.sqrt(values.sum { |v| v * v }).to_f32
    Vecstolite::Embedding.new(values.size) { |i| values[i] / norm }
  end

  # A store of *count* random unit vectors, with the vectors by entry id.
  private def seeded(count : Int32, seed : Int32 = 7, **options)
    rng = Random.new(seed)
    store = Store.open(":memory:", embedder, **options, index: Vecstolite::Index.hnsw(seed: seed))
    vectors = {} of Int64 => Vecstolite::Embedding
    count.times do |i|
      vector = unit(rng, dims)
      vectors[store.add("entry #{i}", vector: vector)] = vector
    end
    {store, vectors, rng}
  end

  # The true nearest *k* among *ids*, by brute force.
  private def nearest(query, vectors, ids : Enumerable(Int64), k : Int32) : Array(Int64)
    ids.to_a
      .sort_by { |id| {-Vecstolite::VECM.dot(query, vectors[id]), id} }
      .first(k)
  end

  describe "routing" do
    it "scans exactly up to the threshold, or below the ratio" do
      store, _, _ = seeded(40, flat_threshold: 2, flat_ratio: 0.1)

      expect(store.exact_search?(2)).to be_true
      expect(store.exact_search?(3)).to be_true
      expect(store.exact_search?(4)).to be_false
      store.close
    end

    it "always filters the index once both limits are zero" do
      store, _, _ = seeded(40, flat_threshold: 0, flat_ratio: 0.0)

      expect(store.exact_search?(1)).to be_false
      expect(store.exact_search?(40)).to be_false
      store.close
    end

    it "uses the documented defaults" do
      store = Store.open(":memory:", embedder)
      expect(store.flat_threshold).to eq 10_000
      expect(store.flat_ratio).to eq 0.05
      expect(store.exact_search?(10_000)).to be_true
      expect(store.exact_search?(10_001)).to be_false
      store.close
    end

    it "rejects a negative threshold and a ratio outside 0 to 1" do
      expect { Store.open(":memory:", embedder, flat_threshold: -1) }.to raise_error(ArgumentError)
      expect { Store.open(":memory:", embedder, flat_ratio: 1.5) }.to raise_error(ArgumentError)
    end
  end

  describe "exact branch" do
    it "returns the true nearest among the allowed entries" do
      store, vectors, rng = seeded(500)
      allowed = vectors.keys.sample(40, rng).to_set

      10.times do
        query = unit(rng, dims)
        found = store.search_vector(query, k: 5, allowed: allowed).map(&.id)
        expect(found).to eq nearest(query, vectors, allowed, 5)
      end
      store.close
    end

    it "finds every member of a tiny set among many entries" do
      store, vectors, rng = seeded(1_000)
      allowed = vectors.keys.sample(3, rng).to_set

      found = store.search_vector(unit(rng, dims), k: 5, allowed: allowed)
      expect(found.map(&.id).to_set).to eq allowed
      store.close
    end

    it "skips tombstoned ids in the set without coming up short" do
      store, vectors, rng = seeded(200)
      allowed = vectors.keys.sample(20, rng).to_set
      doomed = allowed.first(10)
      doomed.each { |id| store.delete(id) }

      query = unit(rng, dims)
      found = store.search_vector(query, k: 5, allowed: allowed).map(&.id)
      expect(found).to eq nearest(query, vectors, allowed - doomed.to_set, 5)
      store.close
    end

    it "matches a Flat store restricted to the same ids" do
      rng = Random.new(11)
      hnsw = Store.open(":memory:", embedder, index: Vecstolite::Index.hnsw(seed: 11))
      flat = Store.open(":memory:", embedder, index: Vecstolite::Index.flat)
      ids = [] of Int64
      300.times do |i|
        vector = unit(rng, dims)
        ids << hnsw.add("entry #{i}", vector: vector)
        flat.add("entry #{i}", vector: vector)
      end
      allowed = ids.sample(30, rng).to_set

      query = unit(rng, dims)
      expect(hnsw.search_vector(query, k: 8, allowed: allowed).map(&.id))
        .to eq flat.search_vector(query, k: 8, allowed: allowed).map(&.id)
      hnsw.close
      flat.close
    end
  end

  describe "post-filter branch" do
    # Recall of the post-filter branch against brute force over the same set,
    # on the index harness's corpus: 2,000 clustered vectors, held-out queries,
    # and its deliberately weak graph (m 8, ef_construction 64), at k = ef = 5.
    #
    # One oversample round isolates the first request, which is sized from the
    # set's share of live entries. With the request fixed at k instead, one
    # round scores about 0.15 at 10%; with three rounds and sizing, every case
    # scores 1.0 and the harness measures nothing.
    #
    # Measured at seed 11: 0.960 unrestricted, 1.0 at 50%, 0.976 at 10% and
    # 0.976 at 6%. Half the entries scores 1.0 by construction — filtering half
    # the beam out widens the request, so it searches harder than an
    # unrestricted query — and has no saturation guard. The smaller sets share
    # one, on their mean: a single seed is too close to 1.0 to guard each.
    let(postfilter_floor) { 0.95 }

    private def postfilter_recall(fraction : Float64) : Float64
      rng = Random.new(11)
      centres = Array.new(50) { Array(Float32).new(dims) { rng.rand(-1.0..1.0).to_f32 } }
      store = Store.open(":memory:", embedder,
        index: Vecstolite::Index.hnsw(m: 8, ef_construction: 64, seed: 11),
        flat_threshold: 0, flat_ratio: 0.0, oversample_rounds: 1)
      vectors = {} of Int64 => Vecstolite::Embedding
      2_000.times do |i|
        vector = near(rng, centres[i % 50], 0.3)
        vectors[store.add("entry #{i}", vector: vector)] = vector
      end
      queries = Array.new(25) { |i| near(rng, centres[i % 50], 0.3) }
      allowed = vectors.keys.sample((2_000 * fraction).to_i, rng).to_set

      matched = queries.sum do |query|
        found = store.search_vector(query, k: 5, ef_search: 5, allowed: allowed).map(&.id).to_set
        (found & nearest(query, vectors, allowed, 5).to_set).size
      end
      store.close
      matched / (queries.size * 5).to_f
    end

    it "keeps recall at half the entries" do
      expect(postfilter_recall(0.5)).to be >= postfilter_floor
    end

    it "keeps recall at 10% and 6% of the entries, without saturating" do
      tenth = postfilter_recall(0.1)
      six_percent = postfilter_recall(0.06)
      expect(tenth).to be >= postfilter_floor
      expect(six_percent).to be >= postfilter_floor

      # A harness that scores a perfect 1.0 cannot register a regression. If
      # this fails, harden the corpus and recalibrate; do not delete it.
      expect((tenth + six_percent) / 2).to be < 1.0
    end

    it "copes with a store smaller than k" do
      store, vectors, rng = seeded(3, flat_threshold: 0, flat_ratio: 0.0)
      allowed = vectors.keys.first(2).to_set

      found = store.search_vector(unit(rng, dims), k: 5, allowed: allowed)
      expect(found.map(&.id).to_set).to eq allowed
      store.close
    end

    it "returns only allowed entries" do
      store, vectors, rng = seeded(300, flat_threshold: 0, flat_ratio: 0.0)
      allowed = vectors.keys.sample(150, rng).to_set

      found = store.search_vector(unit(rng, dims), k: 10, allowed: allowed)
      expect(found).not_to be_empty
      expect(found.all? { |result| allowed.includes?(result.id) }).to be_true
      store.close
    end
  end

  it "returns nothing for an empty set" do
    store, _, rng = seeded(50)
    expect(store.search_vector(unit(rng, dims), allowed: Set(Int64).new)).to be_empty
    store.close
  end

  it "takes the set on a text search too" do
    store = Store.open(":memory:", embedder)
    sky = store.add("The sky is blue.")
    store.add("The sky is very blue today.")
    expect(store.search("blue sky", k: 2, allowed: Set{sky}).map(&.id)).to eq [sky]
    store.close
  end
end
