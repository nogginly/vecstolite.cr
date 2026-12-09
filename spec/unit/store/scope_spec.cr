require "../../spec_helper"

Spectator.describe "Vecstolite::Store scopes" do
  alias Store = Vecstolite::Store(JSON::Any, JSON::Any)
  alias Scope = Vecstolite::Scope

  let(embedder) { Vecstolite::LexicalEmbedder.new(dimensions: 64) }
  let(db_file_name) { File.tempname("vecsto_scope", ".db") }

  after_each { File.delete?(db_file_name) }

  private def with_notes(store, on_delete = "SET NULL") : Nil
    store.transaction do |scope|
      scope.exec "CREATE TABLE IF NOT EXISTS notes (" \
                 "entry_id INTEGER REFERENCES vecsto_entries(id) ON DELETE #{on_delete}, " \
                 "body TEXT NOT NULL)"
    end
  end

  private def note_count(store) : Int64
    store.read { |scope| scope.scalar("SELECT COUNT(*) FROM notes").as(Int64) }
  end

  # ---------------------------------------------------------------------------
  # transaction
  # ---------------------------------------------------------------------------

  describe "#transaction" do
    it "commits store writes and caller rows together" do
      store = Store.open(":memory:", embedder)
      with_notes(store)

      store.transaction do |scope|
        id = store.add("The sky is blue.", vector: embedder.embed("The sky is blue."))
        scope.exec "INSERT INTO notes (entry_id, body) VALUES (?, ?)", id, "sky"
      end

      expect(store.size).to eq 1
      expect(note_count(store)).to eq 1
      store.close
    end

    it "rolls back both when the block raises, and the store stays usable" do
      store = Store.open(db_file_name, embedder)
      with_notes(store)
      store.add("The grass is green.")

      expect {
        store.transaction do |scope|
          id = store.add("The sky is blue.", vector: embedder.embed("The sky is blue."))
          scope.exec "INSERT INTO notes (entry_id, body) VALUES (?, ?)", id, "sky"
          raise "boom"
        end
      }.to raise_error(/boom/)

      expect(store.size).to eq 1
      expect(note_count(store)).to eq 0
      expect(store.search("blue sky", k: 1).first.text).to eq "The grass is green."
      store.add("The sun is bright and warm.")
      expect(store.search("bright sun", k: 1).first.text).to eq "The sun is bright and warm."
      store.close
    end

    it "rolls back and re-raises a store error the caller rescued" do
      store = Store.open(":memory:", embedder)
      store.add("The sky is blue.", key: "sky")

      expect {
        store.transaction do
          store.add("The grass is green.")
          begin
            store.add("Le ciel est bleu.", key: "sky")
          rescue
            # Carrying on is not allowed: the transaction is poisoned.
          end
        end
      }.to raise_error(/already in use/)

      expect(store.size).to eq 1
      store.close
    end

    it "rolls back a raise that comes before any store write" do
      store = Store.open(":memory:", embedder)
      with_notes(store)

      expect {
        store.transaction do |scope|
          scope.exec "INSERT INTO notes (body) VALUES (?)", "orphan"
          raise "boom"
        end
      }.to raise_error(/boom/)

      expect(note_count(store)).to eq 0
      store.close
    end

    it "restores a tombstone when the block raises after a delete" do
      store = Store.open(":memory:", embedder)
      id = store.add("The sky is blue.")

      expect {
        store.transaction do
          store.delete(id)
          raise "boom"
        end
      }.to raise_error(/boom/)

      expect(store.size).to eq 1
      expect(store.get(id).try(&.text)).to eq "The sky is blue."
      store.close
    end

    it "lets store writes, reads and nested transactions join" do
      store = Store.open(":memory:", embedder)
      with_notes(store)
      doomed = store.add("The grass is green.")

      store.transaction do |scope|
        id = store.add("The sky is blue.", vector: embedder.embed("The sky is blue."))
        store.delete(doomed)
        store.transaction do |inner|
          expect(inner).to be scope
          inner.exec "INSERT INTO notes (entry_id, body) VALUES (?, ?)", id, "sky"
        end
        expect(store.read { |inner| inner.scalar("SELECT COUNT(*) FROM notes").as(Int64) }).to eq 1
      end

      expect(store.size).to eq 1
      expect(note_count(store)).to eq 1
      store.close
    end

    it "joins bulk, and rolls its entries, payloads and caller rows back together" do
      store = Store.open(":memory:", embedder)
      with_notes(store)
      texts = ["The sky is blue.", "The grass is green."]
      vectors = embedder.embed_all(texts)

      expect {
        store.transaction do |scope|
          ids = store.bulk do |batch|
            shared = batch.add_payload(JSON::Any.new("shared"))
            texts.each_with_index { |text, i| batch.add(text, vector: vectors[i], payload_id: shared) }
          end
          expect(ids.map { |id| store.get(id).try(&.text) }).to eq texts
          ids.each { |id| scope.exec "INSERT INTO notes (entry_id, body) VALUES (?, ?)", id, "note" }
          raise "boom"
        end
      }.to raise_error(/boom/)

      expect(store.size).to eq 0
      expect(store.stats[:payloads]).to eq 0
      expect(note_count(store)).to eq 0
      store.close
    end

    it "raises on a readonly store" do
      Store.open(db_file_name, embedder) { |store| store.add("The sky is blue.") }

      store = Store.open(db_file_name, embedder, readonly: true)
      expect { store.transaction { } }.to raise_error(Store::Error, /readonly/)
      store.close
    end

    it "refuses compact! and close inside it" do
      store = Store.open(":memory:", embedder)
      id = store.add("The sky is blue.")
      store.delete(id)

      store.transaction do
        expect { store.compact! }.to raise_error(Store::Error, /compact!/)
        expect { store.close }.to raise_error(Store::Error, /close/)
      end

      store.compact!
      expect(store.tombstones).to eq 0
      store.close
    end

    it "refuses a write from another fibre while open" do
      store = Store.open(":memory:", embedder)
      vector = embedder.embed("The sky is blue.")
      outcome = Channel(Exception?).new

      store.transaction do
        spawn do
          store.add("The sky is blue.", vector: vector)
          outcome.send(nil)
        rescue ex
          outcome.send(ex)
        end
        error = outcome.receive
        expect(error.try(&.message)).to match(/another fibre/)
      end

      expect(store.size).to eq 0
      store.close
    end
  end

  # ---------------------------------------------------------------------------
  # read
  # ---------------------------------------------------------------------------

  describe "#read" do
    it "returns the block's value, including nil" do
      store = Store.open(":memory:", embedder)
      with_notes(store)

      expect(store.read { |scope| scope.query_one?("SELECT body FROM notes", as: String) }).to be_nil
      expect(store.read { 42 }).to eq 42
      store.close
    end

    it "works on a readonly store, nested in itself" do
      Store.open(db_file_name, embedder) do |store|
        with_notes(store)
        store.add("The sky is blue.")
      end

      store = Store.open(db_file_name, embedder, readonly: true)
      count = store.read do |scope|
        store.read { |inner| inner.scalar("SELECT COUNT(*) FROM notes").as(Int64) } +
          scope.scalar("SELECT COUNT(*) FROM vecsto_entries").as(Int64)
      end
      expect(count).to eq 1
      expect(store.read { store.search("blue sky", k: 1).size }).to eq 1
      store.close
    end

    it "refuses store writes and transactions inside it" do
      store = Store.open(":memory:", embedder)

      store.read do
        expect { store.add("The sky is blue.") }.to raise_error(Store::Error, /inside a read/)
        expect { store.transaction { } }.to raise_error(Store::Error, /inside a read/)
      end

      expect(store.size).to eq 0
      store.add("The sky is blue.")
      expect(store.size).to eq 1
      store.close
    end

    it "refuses caller SQL that writes, and writes are allowed again afterwards" do
      store = Store.open(":memory:", embedder)
      with_notes(store)

      store.read do |scope|
        expect { scope.exec "INSERT INTO notes (body) VALUES (?)", "sneaky" }.to raise_error
      end

      store.transaction { |scope| scope.exec "INSERT INTO notes (body) VALUES (?)", "fine" }
      expect(note_count(store)).to eq 1
      store.close
    end
  end

  # ---------------------------------------------------------------------------
  # Scope
  # ---------------------------------------------------------------------------

  describe Vecstolite::Scope do
    it "raises when used after its block" do
      store = Store.open(":memory:", embedder)
      kept = nil.as(Scope?)
      store.read { |scope| kept = scope }

      expect { kept.not_nil!.scalar("SELECT 1") }.to raise_error(Scope::Error, /outside the block/)
      store.close
    end

    it "takes arguments as an array" do
      store = Store.open(":memory:", embedder)
      with_notes(store)
      bodies = ["sky", "grass", "sun"]

      store.transaction do |scope|
        bodies.each { |body| scope.exec "INSERT INTO notes (body) VALUES (?)", args: [body] }
      end
      marks = bodies.first(2).map { "?" }.join(", ")
      found = store.read do |scope|
        scope.scalar("SELECT COUNT(*) FROM notes WHERE body IN (#{marks})", args: bodies.first(2)).as(Int64)
      end
      expect(found).to eq 2
      store.close
    end
  end

  # ---------------------------------------------------------------------------
  # caller tables and compaction
  # ---------------------------------------------------------------------------

  describe "caller tables under compact!" do
    {% for rule in ["SET NULL", "CASCADE"] %}
      it "purges a referenced tombstone with ON DELETE {{ rule.id }}" do
        store = Store.open(":memory:", embedder)
        with_notes(store, {{ rule }})
        id = store.add("The sky is blue.")
        store.add("The grass is green.")
        store.transaction { |scope| scope.exec "INSERT INTO notes (entry_id, body) VALUES (?, ?)", id, "sky" }

        store.delete(id)
        store.compact!

        expect(store.tombstones).to eq 0
        referenced = store.read do |scope|
          scope.scalar("SELECT COUNT(*) FROM notes WHERE entry_id IS NOT NULL").as(Int64)
        end
        expect(referenced).to eq 0
        expect(note_count(store)).to eq({{ rule == "SET NULL" ? 1 : 0 }})
        store.close
      end
    {% end %}
  end
end
