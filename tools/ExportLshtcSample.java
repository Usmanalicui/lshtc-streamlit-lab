import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;

/**
 * Export the first N labeled LSHTC4 rows from the Knowm HSQLDB mirror into
 * the competition's whitespace-separated sparse-vector format.
 */
public final class ExportLshtcSample {
    private ExportLshtcSample() {}

    public static void main(String[] args) throws Exception {
        if (args.length < 2 || args.length > 3) {
            throw new IllegalArgumentException(
                "Usage: ExportLshtcSample <database-base-path> <output.txt> [maxRows]"
            );
        }

        Path databaseBase = Path.of(args[0]).toAbsolutePath();
        Path output = Path.of(args[1]).toAbsolutePath();
        int maxRows = args.length == 3 ? Integer.parseInt(args[2]) : 12000;
        String databaseUrl = "jdbc:hsqldb:file:"
            + databaseBase.toString().replace('\\', '/')
            + ";readonly=true;shutdown=true";

        Class.forName("org.hsqldb.jdbc.JDBCDriver");
        Files.createDirectories(output.getParent());

        int rows = 0;
        try (Connection connection = DriverManager.getConnection(databaseUrl, "SA", "");
             PreparedStatement query = connection.prepareStatement(
                 "SELECT LABELS, FEATURES FROM PUBLIC.LSHTC4 "
                     + "WHERE LABELS <> '' ORDER BY ID"
             );
             BufferedWriter writer = Files.newBufferedWriter(output, StandardCharsets.UTF_8)) {
            query.setFetchSize(1000);
            query.setMaxRows(maxRows);
            try (ResultSet result = query.executeQuery()) {
                while (result.next()) {
                    String labels = result.getString("LABELS").trim().replaceAll("[,\\s]+", " ");
                    String features = result.getString("FEATURES").trim();
                    if (labels.isEmpty() || features.isEmpty()) {
                        continue;
                    }
                    writer.write(labels);
                    writer.write(' ');
                    writer.write(features);
                    writer.newLine();
                    rows++;
                }
            }
        }
        System.out.printf("Exported %d labeled rows to %s%n", rows, output);
    }
}
