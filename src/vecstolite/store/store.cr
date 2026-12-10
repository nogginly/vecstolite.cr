require "./repository"
require "./cache_mode"
require "../index/config"

module Vecstolite
  # A vector store backed by SQLite, on disk or in memory.
  #
  # Entries are text plus an embedding, with optional metadata (`M`) and an
  # optional shared payload (`P`). Both types must round-trip through JSON —
  # any `JSON::Serializable` type, `Hash` or primitive will do.
  #
  # ```
  # store = Vecstolite::Store(Meta, Payload).open("notes.db", embedder)
  # id = store.add("The sky is blue.", meta: Meta.new("en"))
  # store.search("colour of the sky", k: 3)
  # store.close
  # ```
  #
  # The block form closes the store — flushing the graph — even if the block
  # raises:
  #
  # ```
  # Vecstolite::Store(Meta, Payload).open("notes.db", embedder) do |store|
  #   store.add("The sky is blue.")
  # end
  # ```
  #
  # Ids returned by `add` are stable: they survive compaction and are never
  # reused. A store is single-threaded; serialise concurrent access yourself.
  class Store(M, P)
    class Error < Exception; end

    DEFAULT_K         =  5
    DEFAULT_EF_SEARCH = 50

    # How many times a search widens to replace deleted hits before returning
    # a short result, rather than escalating to a whole-graph scan.
    DEFAULT_OVERSAMPLE_ROUNDS = 3

    # A search restricted to at most this many entries, or to less than this
    # share of the live entries, scans those entries exactly instead of
    # filtering the index's results.
    DEFAULT_FLAT_THRESHOLD = 10_000
    DEFAULT_FLAT_RATIO     =   0.05

    # An entry as stored. `text` and `meta` are absent on a deleted entry
    # whose space has been released but whose graph node still routes.
    record Entry(M, P),
      id : Int64,
      key : String?,
      text : String?,
      meta : M?,
      payload_id : Int64?,
      payload : P?

    # One search result, scored by cosine similarity where 1.0 is identical.
    record SearchResult(M, P),
      id : Int64,
      key : String?,
      text : String,
      score : Float32,
      meta : M?,
      payload_id : Int64?,
      payload : P?

    getter path : String
    getter embedder : VectorEmbedder
    getter oversample_rounds : Int32
    getter flat_threshold : Int32
    getter flat_ratio : Float64
    getter? closed : Bool

    @repo : Repository
    @cache : NodeCache::Strategy
    @index : Index::Strategy
    @exact : Index::Flat

    # The open scope, if any: how many calls share it, the fibre that opened
    # it, whether a write inside it touched the index, and the first error a
    # write inside it raised.
    @depth = 0
    @owner : Fiber? = nil
    @mode = ScopeMode::Write
    @scope : Scope? = nil
    @dirty = false
    @poison : Exception? = nil

    private enum ScopeMode
      Write
      Read
    end

    # Opens the store at *path*, or `":memory:"` for a private, unshared
    # database that vanishes with the process.
    #
    # Raises `Error` if the database was written by a different embedder or
    # with a different vector dimension, unless *verify_embedder* is false.
    #
    # *oversample_rounds* bounds how hard a search works to replace deleted
    # entries in its results. Each round asks the index for four times as
    # many hits; past the limit, a search returns fewer than `k` rather than
    # slowing to a whole-graph scan. Compacting is what restores full results.
    #
    # *flat_threshold* and *flat_ratio* decide when a search with `allowed:`
    # scans the allowed entries exactly: when there are at most
    # *flat_threshold* of them, or fewer than *flat_ratio* of the live entries.
    def self.open(path : String,
                  embedder : VectorEmbedder,
                  index : Index::Config = Index.hnsw,
                  cache : CacheMode = CacheMode.lru,
                  readonly : Bool = false,
                  create_if_missing : Bool = true,
                  verify_embedder : Bool = true,
                  page_cache_bytes : Int64 = Repository::DEFAULT_PAGE_CACHE_BYTES,
                  oversample_rounds : Int32 = DEFAULT_OVERSAMPLE_ROUNDS,
                  flat_threshold : Int32 = DEFAULT_FLAT_THRESHOLD,
                  flat_ratio : Float64 = DEFAULT_FLAT_RATIO) : self
      new(path, embedder, index, cache, readonly, create_if_missing, verify_embedder,
        page_cache_bytes, oversample_rounds, flat_threshold, flat_ratio)
    end

    # Opens the store, yields it, and closes it even if the block raises.
    def self.open(path : String,
                  embedder : VectorEmbedder,
                  index : Index::Config = Index.hnsw,
                  cache : CacheMode = CacheMode.lru,
                  readonly : Bool = false,
                  create_if_missing : Bool = true,
                  verify_embedder : Bool = true,
                  page_cache_bytes : Int64 = Repository::DEFAULT_PAGE_CACHE_BYTES,
                  oversample_rounds : Int32 = DEFAULT_OVERSAMPLE_ROUNDS,
                  flat_threshold : Int32 = DEFAULT_FLAT_THRESHOLD,
                  flat_ratio : Float64 = DEFAULT_FLAT_RATIO, &)
      store = open(path, embedder, index, cache, readonly, create_if_missing, verify_embedder,
        page_cache_bytes, oversample_rounds, flat_threshold, flat_ratio)
      begin
        yield store
      ensure
        store.close
      end
    end

    protected def initialize(@path : String,
                             @embedder : VectorEmbedder,
                             index_config : Index::Config,
                             cache_mode : CacheMode,
                             @readonly : Bool,
                             create_if_missing : Bool,
                             verify_embedder : Bool,
                             page_cache_bytes : Int64,
                             @oversample_rounds : Int32,
                             @flat_threshold : Int32,
                             @flat_ratio : Float64)
      raise ArgumentError.new("oversample_rounds must be at least 1") if @oversample_rounds < 1
      raise ArgumentError.new("flat_threshold must not be negative") if @flat_threshold < 0
      raise ArgumentError.new("flat_ratio must be between 0 and 1") unless 0.0 <= @flat_ratio <= 1.0
      @closed = false
      @repo = Repository.open(@path,
        dimensions: @embedder.dimensions,
        readonly: @readonly,
        create_if_missing: create_if_missing,
        page_cache_bytes: page_cache_bytes)

      # Unspecified parameters take what this store was built with, so the
      # index below is built with the values actually in force.
      index_config = index_config.resolve(@repo)

      # Assigned before the guarded section below: Crystal does not treat
      # assignments inside a begin/rescue body as definite.
      @cache = cache_mode.build(@repo)
      @index = index_config.build(@repo, @cache)
      @exact = Index::Flat.new(@repo)

      begin
        check_embedder if verify_embedder
        restore_index(index_config)
      rescue ex
        @repo.close
        @closed = true
        raise ex
      end
    end

    # Flushes anything held in memory and closes the database.
    def close : Nil
      return if @closed
      outside_scope!("close")
      unless @readonly
        @repo.transaction do
          @index.flush
          @repo.set_graph_meta(@index.entry_point, @index.max_layer, graph_saved: true)
        end
      end
      @repo.close
      @closed = true
    end

    # -------------------------------------------------------------------------
    # Entries
    # -------------------------------------------------------------------------

    # Adds *text*, returning its stable id. Supply *vector* to skip embedding,
    # and *key* to give the entry an identifier of your own.
    def add(text : String,
            meta : M? = nil,
            payload_id : Int64? = nil,
            key : String? = nil,
            vector : Embedding? = nil) : Int64
      writable!
      embedding = vector || @embedder.embed(text)

      new_id = 0_i64
      store_write(index_changing: true) do
        new_id = @repo.insert_entry(text, embedding, meta.try(&.to_json), payload_id, key)
        @index.add(new_id, embedding)
        record_graph_state
      end
      new_id
    end

    # Adds several entries, and any payloads they share, in one transaction,
    # and returns the new entry ids in the order they were added. Embedding
    # happens before the transaction opens, so a slow embedder never holds the
    # write lock. If anything fails, nothing is kept.
    #
    # Inside `transaction` it joins the open transaction instead; pass
    # `vector:` to `Batch#add` there, or the embedder runs under the lock.
    #
    # A payload added to the batch has no id until the batch commits, so
    # `Batch#add_payload` returns a placeholder that `Batch#add` accepts in
    # place of one:
    #
    # ```
    # store.bulk do |batch|
    #   pair = batch.add_payload(Translation.new("The sky is blue.", "Le ciel est bleu."))
    #   batch.add("The sky is blue.", meta: Lang.new("en"), payload_id: pair)
    #   batch.add("Le ciel est bleu.", meta: Lang.new("fr"), payload_id: pair)
    # end
    # ```
    def bulk(& : Batch(M, P) ->) : Array(Int64)
      writable!
      batch = Batch(M, P).new
      yield batch
      ids = [] of Int64
      return ids if batch.empty?

      prepared = batch.prepare(@embedder)
      store_write(index_changing: true) do
        payload_ids = batch.payloads.map { |payload| @repo.insert_payload(payload.to_json) }
        prepared.each do |item|
          payload_id = batch.resolve(item.payload_id, payload_ids)
          id = @repo.insert_entry(item.text, item.vector, item.meta.try(&.to_json), payload_id, item.key)
          @index.add(id, item.vector)
          ids << id
        end
        record_graph_state
      end
      ids
    end

    def get(id : Int64) : Entry(M, P)?
      readable!
      @repo.entry(id).try { |row| to_entry(row) }
    end

    def get_by_key(key : String) : Entry(M, P)?
      readable!
      @repo.entry_by_key(key).try { |row| to_entry(row) }
    end

    # Live entries, tombstones excluded.
    def size : Int32
      readable!
      @repo.live_count
    end

    # Every entry row, tombstones included.
    def total : Int32
      readable!
      @repo.entry_count
    end

    # Deletes an entry, returning false if it was absent or already deleted.
    #
    # The entry is tombstoned rather than removed: its graph node stays in
    # place as a routing waypoint, because deleting it would sever paths
    # between the live entries it connects. Its text, metadata and payload
    # link are released immediately; `compact!` reclaims the rest.
    def delete(id : Int64) : Bool
      writable!
      deleted = false
      store_write(index_changing: false) { deleted = @repo.tombstone(id) }
      deleted
    end

    def delete_by_key(key : String) : Bool
      writable!
      row = @repo.entry_by_key(key)
      return false if row.nil? || row.deleted
      delete(row.id)
    end

    # Deletes a payload and every entry referencing it, returning how many
    # entries went. Detaching the entries first is what keeps the foreign key
    # satisfied without a second deleted flag on the payload row.
    def delete_payload(id : Int64) : Int32
      writable!
      count = 0
      store_write(index_changing: false) do
        count = @repo.tombstone_by_payload(id)
        @repo.delete_payload(id)
      end
      count
    end

    # Reclaims the space and graph slots held by deleted entries.
    #
    # Tombstoned rows are purged and the graph is rebuilt from the survivors,
    # in one transaction: a failure part way leaves the store exactly as it
    # was. Entry ids and keys are untouched, so anything holding an id keeps
    # working — only positions inside the graph move, and those were never
    # visible.
    #
    # Deliberately manual. A batch of deletions then one `compact!` costs one
    # rebuild; compacting after each deletion would cost one apiece.
    def compact! : Nil
      writable!
      outside_scope!("compact!")
      return if tombstones == 0

      store_write(index_changing: true) do
        # The graph goes first: its nodes reference the entry rows about to
        # be purged, and every position is invalid after a rebuild anyway.
        @index.clear
        @repo.purge_tombstoned
        @repo.each_live_vector { |entry_id, vector| @index.add(entry_id, vector) }
        @index.flush
        # Flushed inside this transaction, so the graph is on disk whatever
        # the cache's usual write-through behaviour.
        @repo.set_graph_meta(@index.entry_point, @index.max_layer, graph_saved: true)
      end
    end

    # Entries deleted but not yet compacted away.
    def tombstones : Int32
      readable!
      @repo.entry_count - @repo.live_count
    end

    # -------------------------------------------------------------------------
    # Payloads
    # -------------------------------------------------------------------------

    def add_payload(payload : P) : Int64
      writable!
      id = 0_i64
      store_write(index_changing: false) { id = @repo.insert_payload(payload.to_json) }
      id
    end

    def get_payload(id : Int64) : P?
      readable!
      @repo.payload(id).try { |json| P.from_json(json) }
    end

    # Replaces a payload's content. Entries are not re-embedded: the embedding
    # comes from the entry's text, not from its payload.
    def update_payload(id : Int64, payload : P) : Bool
      writable!
      updated = false
      store_write(index_changing: false) { updated = @repo.update_payload(id, payload.to_json) }
      updated
    end

    # -------------------------------------------------------------------------
    # Scopes
    # -------------------------------------------------------------------------

    # Runs the block in one write transaction on the store's connection, and
    # yields a `Scope` for the caller's own SQL. Store writes inside the block
    # (`add`, `bulk`, `delete` and the rest) join the same transaction, so the
    # caller's rows and the store's commit or roll back together.
    #
    # If the block raises, everything rolls back and the error propagates. If
    # a store write inside the block raises, the transaction is poisoned: it
    # rolls back and the store's error is raised again when the block returns,
    # even if the caller rescued it. A rollback after an index write rebuilds
    # the index, which takes time proportional to the store's size.
    #
    # Pass `vector:` to `add` inside the block, so the embedder never runs
    # while the write lock is held. Raises on a readonly or closed store, and
    # inside `read`.
    #
    # ```
    # vector = store.embedder.embed(body)
    # store.transaction do |scope|
    #   entry_id = store.add(body, vector: vector)
    #   scope.exec "INSERT INTO notes (entry_id, body) VALUES (?, ?)", entry_id, body
    # end
    # ```
    def transaction(& : Scope ->) : Nil
      writable!
      in_scope(ScopeMode::Write) { |scope| yield scope }
    end

    # Runs the block in one read transaction on the store's connection, yields
    # a `Scope` for the caller's own SQL, and returns the block's value.
    # Searches inside the block see the same state as the caller's queries.
    #
    # Store writes, `transaction`, and caller SQL that writes all raise inside
    # the block. Allowed on a readonly store. Inside `transaction`, it joins
    # the open transaction instead of opening one.
    def read(& : Scope -> T) : T forall T
      readable!
      # Boxed, because T may itself be nilable.
      result = [] of T
      in_scope(ScopeMode::Read) { |scope| result << (yield scope) }
      result.first
    end

    # -------------------------------------------------------------------------
    # Search
    # -------------------------------------------------------------------------

    # Returns up to *k* entries nearest to *query*, nearest first.
    #
    # *allowed*, when given, restricts the results to those entry ids. A small
    # set (see `exact_search?`) is scanned exactly, so the result is the true
    # nearest *k* among them. A larger one filters the index's results, which
    # is fast but approximate, and may return fewer than *k*.
    def search(query : String,
               k : Int32 = DEFAULT_K,
               ef_search : Int32 = DEFAULT_EF_SEARCH,
               allowed : Set(Int64)? = nil) : Array(SearchResult(M, P))
      search_vector(@embedder.embed(query), k, ef_search, allowed)
    end

    # Searches with an embedding you already have.
    def search_vector(query : Embedding,
                      k : Int32 = DEFAULT_K,
                      ef_search : Int32 = DEFAULT_EF_SEARCH,
                      allowed : Set(Int64)? = nil) : Array(SearchResult(M, P))
      readable!
      return [] of SearchResult(M, P) if k <= 0 || @index.size == 0
      if allowed
        return [] of SearchResult(M, P) if allowed.empty?
        # Tombstones are excluded in SQL here; `resolve` is only a backstop.
        return resolve(@exact.search(query, k, allowed: allowed), k) if exact_search?(allowed.size)
      end

      # A graph keeps tombstoned nodes as routing waypoints, so a search can
      # return entries that are no longer live. Ask for more and drop them,
      # widening geometrically. The cap matters: without it a heavily
      # tombstoned store escalates to scanning the whole graph on every query,
      # which is a latency cliff rather than a slow answer. Running `compact!`
      # is what restores full results.
      results = [] of SearchResult(M, P)
      request = first_request(k, allowed)
      @oversample_rounds.times do
        request = Math.min(request, @index.size)
        results = resolve(@index.search(query, k: request, ef: ef_search, allowed: allowed), k)
        break if results.size >= k || request >= @index.size
        request *= 4
      end
      results
    end

    # How many hits to ask the index for first. Unrestricted, *k*. With an
    # allowed set, enough that about twice *k* of them should be allowed,
    # given the share of live entries the set covers.
    private def first_request(k : Int32, allowed : Set(Int64)?) : Int32
      return k unless allowed
      live = @repo.live_count
      return k if live == 0 || allowed.size >= live
      Math.max(k, (2.0 * k * live / allowed.size).ceil.to_i32)
    end

    # True when a search restricted to *allowed_size* entries scans them
    # exactly rather than filtering the index's results.
    #
    # A graph search cannot simply skip disallowed nodes, because they are
    # the roads to allowed ones: it searches as usual and filters afterwards.
    # A selective set would then find few or no allowed entries among the
    # beam, and a caller that treats "no match" as "create" would duplicate
    # data. Scanning a small set exactly is both correct and cheap.
    def exact_search?(allowed_size : Int32) : Bool
      allowed_size <= @flat_threshold || allowed_size < @flat_ratio * @repo.live_count
    end

    # -------------------------------------------------------------------------
    # Observability
    # -------------------------------------------------------------------------

    def stats
      readable!
      cache_stats = @cache.stats
      {
        entries:         @repo.live_count,
        tombstones:      @repo.entry_count - @repo.live_count,
        payloads:        @repo.payload_count,
        indexed_nodes:   @repo.node_count,
        index:           @index.kind,
        dimensions:      @repo.dimensions,
        embedder:        @embedder.model_name,
        cache_mode:      cache_stats[:mode],
        cache_bytes:     cache_stats[:bytes],
        cache_hits:      cache_stats[:hits],
        cache_misses:    cache_stats[:misses],
        cache_evictions: cache_stats[:evictions],
      }
    end

    # -------------------------------------------------------------------------
    # Internals
    # -------------------------------------------------------------------------

    # Collects entries so a bulk block can embed them all at once.
    class Batch(M, P)
      # A payload queued in this batch. It becomes a real id when the batch
      # commits, and is only meaningful to the batch that issued it.
      record PendingPayload, batch_id : UInt64, index : Int32

      # Either a payload that already exists, or one queued in this batch.
      alias PayloadRef = Int64 | PendingPayload

      record Item(M),
        text : String,
        meta : M?,
        payload_id : PayloadRef?,
        key : String?,
        vector : Embedding

      @pending = [] of {String, M?, PayloadRef?, String?, Embedding?}
      @payloads = [] of P

      # :nodoc:
      getter payloads

      # Queues *payload*, returning a placeholder to pass as `payload_id:`.
      def add_payload(payload : P) : PendingPayload
        @payloads << payload
        PendingPayload.new(object_id, @payloads.size - 1)
      end

      def add(text : String,
              meta : M? = nil,
              payload_id : PayloadRef? = nil,
              key : String? = nil,
              vector : Embedding? = nil) : Nil
        if payload_id.is_a?(PendingPayload) && payload_id.batch_id != object_id
          raise ArgumentError.new("Payload placeholder belongs to a different batch.")
        end
        @pending << {text, meta, payload_id, key, vector}
      end

      def empty? : Bool
        @pending.empty? && @payloads.empty?
      end

      def size : Int32
        @pending.size
      end

      # :nodoc:
      # Swaps a placeholder for the id its payload received on insert.
      def resolve(ref : PayloadRef?, payload_ids : Array(Int64)) : Int64?
        case ref
        in PendingPayload then payload_ids[ref.index]
        in Int64          then ref
        in Nil            then nil
        end
      end

      # :nodoc:
      # Embeds everything still lacking a vector, in one call to the embedder.
      def prepare(embedder : VectorEmbedder) : Array(Item(M))
        missing_positions = [] of Int32
        missing_texts = [] of String
        @pending.each_with_index do |pending, position|
          next unless pending[4].nil?
          missing_positions << position
          missing_texts << pending[0]
        end

        embedded = embedder.embed_all(missing_texts)
        vectors = {} of Int32 => Embedding
        missing_positions.each_with_index { |position, i| vectors[position] = embedded[i] }

        @pending.map_with_index do |pending, position|
          text, meta, payload_id, key, vector = pending
          Item(M).new(text, meta, payload_id, key, vector || vectors[position])
        end
      end
    end

    # Turns hits into results, dropping any whose entry is tombstoned, and
    # fetching each payload once however many hits share it.
    private def resolve(hits : Array(Index::Hit), k : Int32) : Array(SearchResult(M, P))
      payloads = {} of Int64 => P?
      results = [] of SearchResult(M, P)

      hits.each do |hit|
        break if results.size >= k
        row = @repo.entry(hit.entry_id)
        next if row.nil? || row.deleted
        text = row.text
        next if text.nil?

        payload = row.payload_id.try do |pid|
          payloads.fetch(pid) { payloads[pid] = get_payload(pid) }
        end

        results << SearchResult(M, P).new(
          id: row.id, key: row.key, text: text, score: hit.score,
          meta: row.meta.try { |json| M.from_json(json) },
          payload_id: row.payload_id, payload: payload
        )
      end

      results
    end

    private def to_entry(row : Repository::EntryRow) : Entry(M, P)
      Entry(M, P).new(
        id: row.id,
        key: row.key,
        text: row.text,
        meta: row.meta.try { |json| M.from_json(json) },
        payload_id: row.payload_id,
        payload: row.payload_id.try { |pid| get_payload(pid) }
      )
    end

    # Records the graph's entry point and height in the same transaction as
    # the nodes they describe, so a crash cannot leave metadata pointing at a
    # graph that was never committed.
    private def record_graph_state : Nil
      @repo.set_graph_meta(@index.entry_point, @index.max_layer,
        graph_saved: @index.fully_persisted?)
    end

    # Runs a store write inside the current scope, opening one if none is
    # open. *index_changing* marks the scope dirty before anything is written,
    # so a write that fails part way through the index still triggers a
    # rebuild. Any error poisons the scope, whether or not a caller rescues it.
    private def store_write(index_changing : Bool, &)
      in_scope(ScopeMode::Write) do
        @dirty = true if index_changing
        begin
          yield
        rescue ex
          @poison ||= ex
          raise ex
        end
      end
    end

    private def in_scope(mode : ScopeMode, &)
      scope = @scope
      if scope && @depth > 0
        join_scope(mode, scope) { |joined| yield joined }
      else
        open_scope(mode) { |opened| yield opened }
      end
    end

    # Steps:
    # 1. Claim the scope for this fibre. A read scope makes the connection
    #    refuse writes, so caller SQL cannot write through it either.
    # 2. Open the SQLite transaction and run the block. If the block returned
    #    but a write inside it failed, raise that error so the transaction
    #    rolls back.
    # 3. After a rollback, rebuild the index if anything touched it: the rows
    #    are restored, but the strategy's in-memory state is not.
    # 4. Release the scope however the block ended.
    private def open_scope(mode : ScopeMode, &)
      scope = @repo.scope
      @owner = Fiber.current
      @mode = mode
      @scope = scope
      @depth = 1
      @dirty = false
      @poison = nil
      begin
        @repo.query_only = true if mode.read?
        @repo.transaction do
          yield scope
          poison = @poison
          raise poison if poison
        end
      rescue ex
        rebuild_index if @dirty
        raise ex
      ensure
        scope.expire
        @repo.query_only = false if mode.read?
        @depth = 0
        @owner = nil
        @scope = nil
        @dirty = false
        @poison = nil
      end
    end

    private def join_scope(mode : ScopeMode, scope : Scope, &)
      unless Fiber.current.same?(@owner)
        raise Error.new("Store is inside a transaction opened by another fibre.")
      end
      raise Error.new("Cannot write inside a read.") if mode.write? && @mode.read?
      @depth += 1
      begin
        yield scope
      ensure
        @depth -= 1
      end
    end

    private def outside_scope!(operation : String) : Nil
      raise Error.new("Cannot #{operation} inside a transaction or read.") if @depth > 0
    end

    private def rebuild_index : Nil
      @index.clear
      @repo.transaction do
        @repo.each_live_vector { |entry_id, vector| @index.add(entry_id, vector) }
        record_graph_state
      end
    end

    # Brings the index in line with the database, then records what it was
    # built with. Recording comes last: a rebuild that fails must not leave
    # metadata describing parameters the stored graph was never built with,
    # or the next open would trust it.
    private def restore_index(config : Index::Config) : Nil
      stored_kind = @repo.meta_text("index_kind")
      same_index = stored_kind == config.kind.to_s && config.compatible_with?(@repo)

      prepare_index(config, same_index)

      return if @readonly
      @repo.set_meta("index_kind", 1, config.kind.to_s) unless stored_kind == config.kind.to_s
      config.record(@repo)
    end

    private def prepare_index(config : Index::Config, same_index : Bool) : Nil
      unless config.graph?
        # A graph left by a previous strategy would go stale as entries are
        # added, so it is discarded rather than left to mislead a later open.
        if @repo.node_count > 0 && !@readonly
          @repo.transaction do
            @repo.clear_nodes
            @repo.set_graph_meta(-1, -1, graph_saved: false)
          end
        end
        return
      end

      return if @repo.entry_count == 0

      meta = @repo.graph_meta
      if same_index && meta[:graph_saved] && @repo.node_count > 0
        @cache.load
        @index.reset_with(meta[:entry_point], meta[:max_layer])
        return
      end

      # The graph was never persisted, or was built by a different strategy or
      # with incompatible parameters. The vectors are the source of truth.
      raise Error.new("Index must be rebuilt, but the store is readonly.") if @readonly
      rebuild_index
    end

    private def check_embedder : Nil
      stored = @repo.embedder_name
      if stored.nil?
        @repo.embedder_name = @embedder.model_name unless @readonly
        return
      end

      return if stored == @embedder.model_name
      raise Error.new(
        "Database was written with embedder '#{stored}' but '#{@embedder.model_name}' " \
        "was supplied. Vectors from different models are not comparable; pass " \
        "verify_embedder: false only if you know they are."
      )
    end

    private def readable! : Nil
      raise Error.new("Store is closed.") if @closed
    end

    private def writable! : Nil
      readable!
      raise Error.new("Store is readonly.") if @readonly
    end
  end
end
