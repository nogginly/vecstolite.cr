require "db"

module Vecstolite
  # Runs the caller's own SQL on a store's connection, inside the block of
  # `Store#transaction` or `Store#read`. Every method takes either positional
  # arguments or an `args:` array, as `DB::QueryMethods` does.
  #
  # A scope is valid only inside the block that yielded it, and raises
  # `Scope::Error` afterwards. Do not write to `vecsto_*` tables: they belong
  # to the store. Inside `Store#read`, any write raises.
  #
  # ```
  # store.transaction do |scope|
  #   scope.exec "CREATE TABLE IF NOT EXISTS notes (entry_id INTEGER, body TEXT)"
  # end
  # count = store.read { |scope| scope.scalar("SELECT COUNT(*) FROM notes").as(Int64) }
  # ```
  class Scope
    class Error < Exception; end

    # :nodoc:
    def initialize(@db : DB::Connection)
      @live = true
    end

    def exec(sql : String, *args_, args : Array? = nil) : DB::ExecResult
      live!
      @db.exec(sql, *args_, args: args)
    end

    # Yields the `DB::ResultSet` and returns the block's value.
    def query(sql : String, *args_, args : Array? = nil, &)
      live!
      @db.query(sql, *args_, args: args) { |rows| yield rows }
    end

    # Reads the single row as *as*, a type or a tuple of types. Raises if
    # there is no row.
    def query_one(sql : String, *args_, args : Array? = nil, as type)
      live!
      @db.query_one(sql, *args_, args: args, as: type)
    end

    # As `query_one`, but returns `nil` when there is no row.
    def query_one?(sql : String, *args_, args : Array? = nil, as type)
      live!
      @db.query_one?(sql, *args_, args: args, as: type)
    end

    # Returns the first column of the first row.
    def scalar(sql : String, *args_, args : Array? = nil)
      live!
      @db.scalar(sql, *args_, args: args)
    end

    # :nodoc:
    def expire : Nil
      @live = false
    end

    private def live! : Nil
      raise Error.new("Scope used outside the block that yielded it.") unless @live
    end
  end
end
